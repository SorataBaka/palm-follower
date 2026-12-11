from launch_ros.actions import Node

from launch import LaunchDescription


def generate_launch_description():
    return LaunchDescription(
        [
            Node(package="hello", namespace="hello", executable="hello_publisher"),
            Node(package="hello", namespace="hello", executable="hello_subscriber"),
        ]
    )
