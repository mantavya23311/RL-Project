from setuptools import setup
package_name = 'omx_gsde_sac'
setup(name=package_name, version='0.1.0', packages=[package_name],
      data_files=[('share/ament_index/resource_index/packages', ['resource/' + package_name]),
                  ('share/' + package_name, ['package.xml'])],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='Student', maintainer_email='student@example.com',
      description='gSDE / elliptical gSDE vs SAC reaching on OpenMANIPULATOR-X',
      license='Apache-2.0',
      entry_points={'console_scripts': [
          'policy_runner = omx_gsde_sac.policy_runner:main',
          'compare_logs = omx_gsde_sac.compare_logs:main']})
