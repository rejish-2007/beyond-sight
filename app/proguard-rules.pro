# Add project specific ProGuard rules here.
# By default, the flags in this file are appended to flags specified
# in C:\Users\Rejish\AppData\Local\Android\Sdk/tools/proguard/proguard-android.txt
# You can edit the include path and order by changing the proguardFiles
# directive in build.gradle.kts.
#
# For more details, see
#   http://developer.android.com/guide/developing/tools-adbi/proguard.html

# Keep native methods and their descriptors for JNI
-keepclasseswithmembernames,includedescriptorclasses class * {
    native <methods>;
}

# Keep attributes for reflection and annotations
-keepattributes Signature, InnerClasses, EnclosingMethod, *Annotation*, EnclosingMethod

# UVCCamera (serenegiant)
-keep class com.serenegiant.** { *; }
-keep interface com.serenegiant.** { *; }
-keep class com.serenegiant.usb.** { *; }

# Google Generative AI (Gemini)
-keep class com.google.ai.client.generativeai.** { *; }
-keepclassmembers class com.google.ai.client.generativeai.type.** { *; }

# Moshi (used by Gemini SDK)
-keep class com.squareup.moshi.** { *; }
-dontwarn com.squareup.moshi.**

# libausbc / libuvc specific rules
-keep class com.herohan.uvcutils.** { *; }
-keep class com.herohan.libausbc.** { *; }

# OkHttp / Retrofit
-keep class okhttp3.** { *; }
-keep interface okhttp3.** { *; }
-dontwarn okhttp3.**
-keep class retrofit2.** { *; }
-dontwarn retrofit2.**

# Ktor
-keep class io.ktor.** { *; }
-dontwarn io.ktor.**
