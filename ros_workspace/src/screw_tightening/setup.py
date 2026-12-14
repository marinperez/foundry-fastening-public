import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'screw_tightening'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='foundry',
    maintainer_email='foundry@todo.todo',
    description='Find the ring, find its screws, tighten each one (RO1 + Atlas Copco).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'screw_cell = screw_tightening.screwing_cell:main',
            'align_test = screw_tightening.align_test:main',
            'holes_view = screw_tightening.holes_view:main',
        ],
    },
)
