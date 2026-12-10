"""
DYNAMIXEL XM430-W350-T bus interface (Protocol 2.0, DYNAMIXEL SDK).

Only EEPROM items written: Operating Mode (11) and Current Limit (38),
always with torque disabled. ID, baud rate, Drive Mode and position limits
are never written.
"""

import time
import numpy as np

IDS = [11, 12, 13, 14]            # J1..J4 (gripper ID 15 is never touched)

ADDR_MODEL_NUMBER = 0
ADDR_DRIVE_MODE = 10              # read only
ADDR_OPERATING_MODE = 11
ADDR_CURRENT_LIMIT = 38
ADDR_TORQUE_ENABLE = 64
ADDR_HW_ERROR = 70
ADDR_BUS_WATCHDOG = 98
ADDR_GOAL_CURRENT = 102
ADDR_PROFILE_ACCEL = 108          # RAM
ADDR_PROFILE_VELOCITY = 112       # RAM
ADDR_GOAL_POSITION = 116
ADDR_PRESENT = 126                # current(2) + velocity(4) + position(4)
LEN_PRESENT = 10

MODE_CURRENT = 0
MODE_POSITION = 3
WATCHDOG_VALUE = 5                # 5 * 20 ms = 100 ms

CURRENT_UNIT = 2.69e-3                      # A
VELOCITY_UNIT = 0.229 * 2.0 * np.pi / 60.0  # rad/s
POSITION_UNIT = 2.0 * np.pi / 4096.0        # rad

CURRENT_LIMIT_COUNTS = np.array([186, 372, 372, 372])   # Table 1


class BusError(RuntimeError):
    pass


def to_signed(value, n_bytes):
    limit = 1 << (8 * n_bytes - 1)
    return value - (1 << (8 * n_bytes)) if value >= limit else value


def rad_to_pulse(q):
    return int(round(q / POSITION_UNIT)) + 2048


class DxlBus:

    def __init__(self, port_name, baud=1_000_000):
        import dynamixel_sdk as sdk
        self.sdk = sdk
        self.port = sdk.PortHandler(port_name)
        self.ph = sdk.PacketHandler(2.0)

        if not self.port.openPort():
            raise BusError(f"Could not open port {port_name}")
        if not self.port.setBaudRate(baud):
            raise BusError(f"Could not set baud rate {baud}")
        self.baud = baud

        self.reader = sdk.GroupSyncRead(
            self.port, self.ph, ADDR_PRESENT, LEN_PRESENT)
        for i in IDS:
            if not self.reader.addParam(i):
                raise BusError(f"Sync read addParam failed for ID {i}")

        self.writer = sdk.GroupSyncWrite(
            self.port, self.ph, ADDR_GOAL_CURRENT, 2)
        self.torque_writer = sdk.GroupSyncWrite(
            self.port, self.ph, ADDR_TORQUE_ENABLE, 1)
        self.goal_writer = sdk.GroupSyncWrite(
            self.port, self.ph, ADDR_GOAL_POSITION, 4)

    # ---------------- single-register access ----------------

    def _io(self, call, what):
        message = ""
        for _ in range(3):
            result = call()
            comm, err = result[-2], result[-1]
            if comm == self.sdk.COMM_SUCCESS and (err & 0x7F) == 0:
                return result[:-2]
            message = (self.ph.getTxRxResult(comm)
                       if comm != self.sdk.COMM_SUCCESS
                       else self.ph.getRxPacketError(err))
            time.sleep(0.01)
        raise BusError(f"{what} failed: {message}")

    def read(self, dxl_id, address, n_bytes):
        fn = {1: self.ph.read1ByteTxRx, 2: self.ph.read2ByteTxRx,
              4: self.ph.read4ByteTxRx}[n_bytes]
        return self._io(lambda: fn(self.port, dxl_id, address),
                        f"read ID {dxl_id} addr {address}")[0]

    def write(self, dxl_id, address, value, n_bytes):
        fn = {1: self.ph.write1ByteTxRx, 2: self.ph.write2ByteTxRx,
              4: self.ph.write4ByteTxRx}[n_bytes]
        value = int(value) & ((1 << (8 * n_bytes)) - 1)
        self._io(lambda: fn(self.port, dxl_id, address, value),
                 f"write ID {dxl_id} addr {address}")

    # ---------------- cyclic communication ----------------

    def read_state(self, tries=5):
        """Group Sync Read, retried on a bad packet. Returns q [rad], qd [rad/s], current [A]."""
        for attempt in range(tries):
            try:
                return self._read_state_once()
            except BusError:
                if attempt == tries - 1:
                    raise
                time.sleep(0.005)
                self.port.clearPort()            # drop the rest of the broken packet

    def _read_state_once(self):
        comm = self.reader.txRxPacket()
        if comm != self.sdk.COMM_SUCCESS:
            raise BusError("Group Sync Read failed: "
                           + self.ph.getTxRxResult(comm))

        q, qd, cur = np.zeros(4), np.zeros(4), np.zeros(4)
        for j, i in enumerate(IDS):
            if not self.reader.isAvailable(i, ADDR_PRESENT, LEN_PRESENT):
                raise BusError(f"Sync read data missing for ID {i}")
            c = to_signed(self.reader.getData(i, 126, 2), 2)
            v = to_signed(self.reader.getData(i, 128, 4), 4)
            p = to_signed(self.reader.getData(i, 132, 4), 4)
            cur[j] = c * CURRENT_UNIT
            qd[j] = v * VELOCITY_UNIT
            q[j] = (p - 2048) * POSITION_UNIT
        return q, qd, cur

    def write_current_counts(self, counts):
        """One Group Sync Write of all four goal currents."""
        self.writer.clearParam()
        for j, i in enumerate(IDS):
            value = int(counts[j]) & 0xFFFF
            self.writer.addParam(i, [value & 0xFF, value >> 8])
        if self.writer.txPacket() != self.sdk.COMM_SUCCESS:
            raise BusError("Group Sync Write failed")

    def write_goal_positions(self, q):
        """One Group Sync Write of the four goal positions [rad] (Position Control Mode)."""
        self.goal_writer.clearParam()
        for j, i in enumerate(IDS):
            v = rad_to_pulse(q[j]) & 0xFFFFFFFF
            self.goal_writer.addParam(i, [v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF])
        if self.goal_writer.txPacket() != self.sdk.COMM_SUCCESS:
            raise BusError("Group Sync Write (goal position) failed")

    def torque_off_all(self):
        """Emergency path: broadcast torque disable, then confirm."""
        # Ctrl+C can interrupt a packet and leave the SDK port marked busy.
        self.port.is_using = False
        for _ in range(3):
            self.torque_writer.clearParam()
            for i in IDS:
                self.torque_writer.addParam(i, [0])
            self.torque_writer.txPacket()
            time.sleep(0.005)
        for i in IDS:
            try:
                self.write(i, ADDR_TORQUE_ENABLE, 0, 1)
            except BusError as exc:
                print("WARNING:", exc, "- SWITCH OFF THE 12 V SUPPLY")

    def reopen(self):
        """Close and reopen the serial port to recover from a stuck / corrupted stream."""
        try:
            self.port.closePort()
        except Exception:
            pass
        self.port.is_using = False
        if not (self.port.openPort() and self.port.setBaudRate(self.baud)):
            raise BusError("could not reopen the serial port")

    def close(self):
        self.port.closePort()
