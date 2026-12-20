set(SOURCES_AMR_LEARNING 
    main.cpp
)
set_source_files_properties(${SOURCES_AMR_LEARNING} PROPERTIES LANGUAGE CUDA)

add_executable(amr-learning ${SOURCES_AMR_LEARNING} ${HEADERS_BOXERT_TEST})

# set_target_properties(boxer-test PROPERTIES
#     CUDA_STANDARD 17
#     CUDA_STANDARD_REQUIRED ON
#     CUDA_SEPARABLE_COMPILATION ON
#     CUDA_RESOLVE_DEVICE_SYMBOLS ON
# )

target_link_libraries(amr-learning PRIVATE amrex treesap Boxer::boxer)