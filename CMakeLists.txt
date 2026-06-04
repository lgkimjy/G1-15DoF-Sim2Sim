cmake_minimum_required(VERSION 3.16)

project(G1_Sim2Sim LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_definitions(CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

set(TEMPLATE_MUJOCO_SOURCE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/include/3rd-parties/mujoco"
  CACHE PATH "Path to the MuJoCo source tree")

if(NOT EXISTS "${TEMPLATE_MUJOCO_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "MuJoCo source tree not found.\n"
    "Clone MuJoCo into include/3rd-parties/mujoco, for example:\n"
    "  git clone --branch 3.2.6 --depth 1 https://github.com/google-deepmind/mujoco.git include/3rd-parties/mujoco\n"
    "or configure with -DTEMPLATE_MUJOCO_SOURCE_DIR=/path/to/mujoco")
endif()

set(MUJOCO_BUILD_EXAMPLES OFF CACHE BOOL "Build MuJoCo examples" FORCE)
set(MUJOCO_BUILD_SIMULATE ON CACHE BOOL "Build MuJoCo simulate library" FORCE)
set(MUJOCO_BUILD_TESTS OFF CACHE BOOL "Build MuJoCo tests" FORCE)
add_subdirectory("${TEMPLATE_MUJOCO_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/mujoco")

set(QPOASES_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/3rd-parties/qpOASES")
if(NOT EXISTS "${QPOASES_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "qpOASES source tree not found.\n"
    "Expected it at include/3rd-parties/qpOASES")
endif()
set(QPOASES_BUILD_EXAMPLES OFF CACHE BOOL "Build qpOASES examples" FORCE)
set(QPOASES_AVOID_LA_NAMING_CONFLICTS OFF CACHE BOOL "Avoid BLAS/LAPACK naming conflicts" FORCE)
add_subdirectory("${QPOASES_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/qpOASES")

find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C HL CXX)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(pinocchio CONFIG REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AddInterfaceSimulate.cmake")

include(cmake/OnnxRuntime.cmake)


file(GLOB FSM_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/include/StateMachine/FSM_*.cpp"
)

add_executable(G1_Sim2Sim
  src/main.cpp
  src/MJSimulationBridge.cpp
  include/KinDyn/RobotModel.cpp
  include/StateMachine/StateMachineCtrl.cpp
  include/Interface/MuJoCo/SimulationInterface.cpp
  include/Controller/OnnxParser/OnnxPolicy.cpp
  include/Controller/Hybrid/decomposed_wbc.cpp
  ${FSM_SOURCES}
)

target_include_directories(G1_Sim2Sim PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${QPOASES_SOURCE_DIR}/include"
  "${TEMPLATE_MUJOCO_SOURCE_DIR}/simulate"
  "${TEMPLATE_MUJOCO_SOURCE_DIR}/sample"
  ${HDF5_INCLUDE_DIRS}
)

target_link_libraries(G1_Sim2Sim PRIVATE
  Eigen3::Eigen
  yaml-cpp::yaml-cpp
  pinocchio::pinocchio
  mujoco_template_simulate
  onnxruntime::onnxruntime 
  qpOASES
  mujoco::mujoco
  glfw
  Threads::Threads
  ${HDF5_LIBRARIES}
)

set_target_properties(G1_Sim2Sim PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
