# Build time only: compile one tracked source of a target as several TUs, one per value of a part macro.
#
#   strix_tu_parts(<target> <source> <MACRO> <last-part>)
#
# The tracked source stays in the target as part 0 (<MACRO>=0). Parts 1..<last-part> are build-tree copies made by
# StrixTuPart.cmake (each starts with #line 1 "<source>", so diagnostics and __FILE__ name the real file), compiled
# in the same target with <MACRO>=k and the tracked source's own COMPILE_DEFINITIONS / COMPILE_OPTIONS, so every part
# sees the flags and macro state of the single TU it replaces. The source decides what each part holds; compiled with
# no part macro it must still be the whole file.
#
# Call it in the directory that defines the target, after the source-level properties of <source> are set, and only
# for a source that one target compiles: the part 0 definition is a property of the source file.
function(strix_tu_parts target source macro last)
    if(NOT TARGET ${target})
        message(FATAL_ERROR "strix_tu_parts: ${target} is not a target")
    endif()
    if(NOT last MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "strix_tu_parts: the last part of ${source} must be a positive integer, got '${last}'")
    endif()
    get_filename_component(tracked "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    get_target_property(target_sources_list ${target} SOURCES)
    set(listed FALSE)
    foreach(item IN LISTS target_sources_list)
        get_filename_component(item_path "${item}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        if(item_path STREQUAL tracked)
            set(listed TRUE)
        endif()
    endforeach()
    if(NOT listed OR NOT EXISTS "${tracked}")
        message(FATAL_ERROR "strix_tu_parts: ${source} is not a source of ${target}")
    endif()
    get_source_file_property(definitions "${source}" COMPILE_DEFINITIONS)
    get_source_file_property(options "${source}" COMPILE_OPTIONS)
    if(definitions MATCHES "(^|;)${macro}(=|;|$)")
        message(FATAL_ERROR "strix_tu_parts: ${source} already defines ${macro}")
    endif()
    get_filename_component(stem "${tracked}" NAME_WLE)
    get_filename_component(extension "${tracked}" LAST_EXT)
    set(part_script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/StrixTuPart.cmake")
    foreach(part RANGE 1 ${last})
        set(copy "${CMAKE_CURRENT_BINARY_DIR}/tu_parts/${stem}_part${part}${extension}")
        add_custom_command(
            OUTPUT "${copy}"
            COMMAND "${CMAKE_COMMAND}" "-DIN=${tracked}" "-DOUT=${copy}" -P "${part_script}"
            DEPENDS "${tracked}" "${part_script}"
            VERBATIM
        )
        target_sources(${target} PRIVATE "${copy}")
        set(part_definitions "${macro}=${part}")
        if(definitions)
            list(APPEND part_definitions ${definitions})
        endif()
        set_source_files_properties("${copy}" PROPERTIES COMPILE_DEFINITIONS "${part_definitions}")
        if(options)
            set_source_files_properties("${copy}" PROPERTIES COMPILE_OPTIONS "${options}")
        endif()
    endforeach()
    set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_DEFINITIONS "${macro}=0")
endfunction()
