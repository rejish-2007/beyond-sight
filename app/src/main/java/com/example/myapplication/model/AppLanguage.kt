package com.example.myapplication.model

enum class AppLanguage(
    val code: String,
    val displayName: String,
    val scriptRegex: String
) {
    ENGLISH("en-IN", "English", "[\\u0020-\\u007E]+"),
    TAMIL("ta-IN", "தமிழ்", "[\\u0B80-\\u0BFF]+"),
    HINDI("hi-IN", "हिन्दी", "[\\u0900-\\u097F]+"),
    TELUGU("te-IN", "తెలుగు", "[\\u0C00-\\u0C7F]+"),
    MALAYALAM("ml-IN", "മലയാളം", "[\\u0D00-\\u0D7F]+"),
    KANNADA("kn-IN", "ಕನ್ನಡ", "[\\u0C80-\\u0CFF]+")
}
