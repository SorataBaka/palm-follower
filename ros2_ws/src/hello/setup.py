import os
from glob import glob

from setuptools import setup

package_name = "hello"

setup(
    name=package_name,
    version="0.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name), glob("launch/*_launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ubuntu",
    maintainer_email="ubuntu@todo.todo",
    description="TODO: Package Description",
    license="TODO: License declaration",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "hello_node = hello.hello_node:main",
            "hello_publisher = hello.hello_publisher:main",
            "hello_subscriber = hello.hello_subscriber:main",
            "hello_test = hello.drive_stop:main",
            "gesture_drive = hello.gesture_drive:main",
            "camera_view = hello.camera_view:main",
            "palm_follow = hello.palm_follow:main",
        ]
    },
)
