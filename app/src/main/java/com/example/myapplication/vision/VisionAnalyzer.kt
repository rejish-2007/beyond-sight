package com.example.myapplication.vision

import com.example.myapplication.model.AppLanguage
import com.example.myapplication.model.VisionAnalysisResult

interface VisionAnalyzer {
    suspend fun analyzeFrame(
        image: ByteArray,
        prompt: String? = null,
        language: AppLanguage = AppLanguage.ENGLISH
    ): Result<VisionAnalysisResult>
}
