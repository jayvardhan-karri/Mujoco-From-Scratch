cmake_minimum_required(VERSION 3.8)
project(simple_arm_description)

find_package(ament_cmake REQUIRED)

# A description package has no code: it just installs its files into share/.
install(DIRECTORY urdf meshes mjcf config launch
        DESTINATION share/${PROJECT_NAME})

ament_package()
