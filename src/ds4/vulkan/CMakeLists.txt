find_package(Vulkan REQUIRED COMPONENTS glslangValidator)
find_program(SPIRV_VAL spirv-val REQUIRED)
set(shader ${CMAKE_CURRENT_BINARY_DIR}/expert.spv)
add_custom_command(OUTPUT "${shader}"
  COMMAND Vulkan::glslangValidator -V --target-env vulkan1.1 -o "${shader}" "${CMAKE_CURRENT_SOURCE_DIR}/expert.comp"
  COMMAND "${SPIRV_VAL}" --target-env vulkan1.1 "${shader}"
  DEPENDS expert.comp VERBATIM)
add_executable(maya-ds4-vulkan-expert expert.cpp "${shader}")
set(MAYA_EXPERT_SPV "${shader}" CACHE FILEPATH "Path to the compiled expert shader at runtime")
target_compile_definitions(maya-ds4-vulkan-expert PRIVATE MAYA_EXPERT_SPV="${MAYA_EXPERT_SPV}")
target_link_libraries(maya-ds4-vulkan-expert PRIVATE Vulkan::Vulkan)
add_executable(maya-ds4-expert-reference reference.cpp)
foreach(target maya-ds4-vulkan-expert maya-ds4-expert-reference)
  target_include_directories(${target} PRIVATE ../../ik2 ../../../third_party/ggml)
endforeach()

