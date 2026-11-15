package com.example.myapplication.settings

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.myapplication.model.AppLanguage
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.dataStore: DataStore<Preferences> by preferencesDataStore(name = "settings")

class SettingsManager(private val context: Context) {
    private val languageKey = stringPreferencesKey("app_language")
    private val aiFpsKey = floatPreferencesKey("ai_fps")

    val selectedLanguage: Flow<AppLanguage> = context.dataStore.data.map { preferences ->
        val languageName = preferences[languageKey] ?: AppLanguage.ENGLISH.name
        try {
            AppLanguage.valueOf(languageName)
        } catch (e: IllegalArgumentException) {
            AppLanguage.ENGLISH
        }
    }

    val aiFps: Flow<Float> = context.dataStore.data.map { preferences ->
        preferences[aiFpsKey] ?: 2f
    }

    suspend fun setLanguage(language: AppLanguage) {
        context.dataStore.edit { preferences ->
            preferences[languageKey] = language.name
        }
    }

    suspend fun setAiFps(fps: Float) {
        context.dataStore.edit { preferences ->
            preferences[aiFpsKey] = fps
        }
    }
}
