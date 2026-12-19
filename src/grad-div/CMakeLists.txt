set(SOURCES_GRAD_DIV
    main.cpp
)
set_source_files_properties(${SOURCES_GRAD_DIV} PROPERTIES LANGUAGE CUDA)

add_executable(grad-div ${SOURCES_GRAD_DIV})

target_link_libraries(grad-div PRIVATE amrex treesap)