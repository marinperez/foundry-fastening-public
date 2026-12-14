from setuptools import find_packages, setup

package_name = 'screw_perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='foundry',
    maintainer_email='foundry@todo.todo',
    description='TODO: Package description',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'screw_detector = screw_perception.screw_detector:main',
            'part_goal = screw_perception.part_goal:main',
            'detect_screw_heads = screw_perception.detect_screw_heads:main',
            'ring_guided_live = screw_perception.ring_guided_live:main',
            'screw_order_live = screw_perception.screw_order_live:main',
            'screw_order_offline = screw_perception.screw_order_offline:main',
        ],
    },
)
