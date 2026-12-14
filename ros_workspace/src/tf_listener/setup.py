from setuptools import find_packages, setup

package_name = 'tf_listener'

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
            'tf_listener = tf_listener.tf_listener:main',
            'static_tf_transform = tf_listener.static_tf_transform:main',
            'pose_to_tf = tf_listener.pose_to_tf:main',
        ],
    },
)
