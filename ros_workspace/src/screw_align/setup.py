from setuptools import find_packages, setup

package_name = 'screw_align'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='foundry',
    maintainer_email='foundry@todo.todo',
    description='Live screw-head tracker and closed-loop bit alignment.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'screw_tracker = screw_align.tracker_node:main',
        ],
    },
)
