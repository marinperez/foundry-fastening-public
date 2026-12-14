import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'tighten_anything'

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
    description='Tighten the screws of a flat-topped part of any shape, any number of screws, random order.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'screw_anything = tighten_anything.screw_anything:main',
            'anything_offline = tighten_anything.offline:main',
        ],
    },
)
