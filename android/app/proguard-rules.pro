# Preserve JNI entry points when R8 minification is enabled in release builds.
-keepclasseswithmembernames class * {
    native <methods>;
}
-keep class dev.tuandung222.edgeasr.** {
    native <methods>;
}
-keep class com.k2fsa.sherpa.onnx.** { *; }
-dontwarn com.k2fsa.sherpa.onnx.**
-dontwarn org.apache.commons.compress.**
