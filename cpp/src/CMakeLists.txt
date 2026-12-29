option(BUILD_H2 "Build H2 deploy targets" ON)
option(BUILD_AUDIO_THREAD "Build shared audio thread library" ON)

add_subdirectory(TRTInference)

if(BUILD_H2)
  add_subdirectory(h2)
endif()

if(BUILD_AUDIO_THREAD)
  add_subdirectory(audio_thread)
endif()
