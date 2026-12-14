import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'charuco_servo'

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
    description='ChArUco board detection, goal frames above the board, and a MoveIt move '
                'to the goal for the Standard Bots RO1.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'charuco_detector = charuco_servo.charuco_detector:main',
            'charuco_goal_publisher = charuco_servo.charuco_goal_publisher:main',
            'move_to_charuco = charuco_servo.move_to_charuco:main',
            'charuco_screwing = charuco_servo.charuco_screwing:main',
            'tcp_tap_test = charuco_servo.tcp_tap_test:main',
            'tap_summary = charuco_servo.tap_summary:main',
            'tip_cam_check = charuco_servo.tip_cam_check:main',
            'tap_fit = charuco_servo.tap_fit:main',
        ],
    },
)