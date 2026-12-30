package com.example.myapplication

import android.Manifest
import android.os.Bundle
import android.text.format.DateFormat
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material.icons.rounded.*
import androidx.compose.material.icons.automirrored.rounded.Help
import androidx.compose.material.icons.automirrored.rounded.AltRoute
import androidx.compose.material3.*
import androidx.compose.material3.adaptive.ExperimentalMaterial3AdaptiveApi
import androidx.compose.material3.adaptive.layout.AnimatedPane
import androidx.compose.material3.adaptive.layout.ListDetailPaneScaffold
import androidx.compose.material3.adaptive.navigation.rememberListDetailPaneScaffoldNavigator
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.ViewModelProvider
import androidx.navigation3.runtime.NavEntry
import androidx.navigation3.runtime.NavKey
import androidx.navigation3.runtime.rememberNavBackStack
import androidx.navigation3.ui.NavDisplay
import com.example.myapplication.vision.GeminiKeyManager
import com.example.myapplication.camera.CameraSource
import com.example.myapplication.camera.CameraSystemManager
import com.example.myapplication.model.*
import com.example.myapplication.processor.FrameProcessor
import com.example.myapplication.settings.SettingsManager
import com.example.myapplication.ui.theme.MyApplicationTheme
import com.example.myapplication.vision.VisionAnalyzer
import com.example.myapplication.vision.GeminiRequestGate
import com.example.myapplication.vision.GeminiVisionAnalyzer
import com.google.accompanist.permissions.ExperimentalPermissionsApi
import com.google.accompanist.permissions.rememberMultiplePermissionsState
import com.jiangdg.ausbc.widget.AspectRatioTextureView
import kotlinx.serialization.Serializable
import androidx.compose.ui.tooling.preview.Preview

@Preview(showBackground = true, device = "spec:width=411dp,height=891dp,dpi=420")
@Composable
fun MainScreenPreview() {
    MyApplicationTheme {
        Surface {
            Column(modifier = Modifier.fillMaxSize()) {
                Box(
                    modifier = Modifier
                        .height(300.dp)
                        .fillMaxWidth()
                        .padding(16.dp)
                        .background(Color.Black, MaterialTheme.shapes.large),
                    contentAlignment = Alignment.Center
                ) {
                    Text("Camera Preview Placeholder", color = Color.White)
                }
                
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
                    elevation = CardDefaults.cardElevation(defaultElevation = 4.dp)
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(16.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column {
                            Text("System Status", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                            Text("BT: Enabled | Net: WiFi", style = MaterialTheme.typography.bodySmall)
                        }
                        Icon(Icons.Rounded.Settings, contentDescription = null)
                    }
                }
                
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 8.dp),
                    color = MaterialTheme.colorScheme.errorContainer,
                    shape = MaterialTheme.shapes.large
                ) {
                    Column(modifier = Modifier.padding(16.dp)) {
                        Text("LAST ALERT", style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Black)
                        Text("Obstacle detected: Chair at 2 meters", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                    }
                }
            }
        }
    }
}

@Serializable
object DashboardRoute : NavKey

class MainActivity : ComponentActivity() {
    private lateinit var viewModel: MainViewModel
    private lateinit var activityCameraManager: CameraSystemManager
    private lateinit var activityFrameProcessor: FrameProcessor

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val usbCameraManager = UsbCameraManager(this)
        val frameProcessor = FrameProcessor()
        val cameraSystemManager = CameraSystemManager(this, usbCameraManager, frameProcessor)
        activityFrameProcessor = frameProcessor
        activityCameraManager = cameraSystemManager
        val settingsManager = SettingsManager(this)
        
        val apiKeys = listOf(
            BuildConfig.GEMINI_API_KEY,
            BuildConfig.GEMINI_API_KEY_1,
            BuildConfig.GEMINI_API_KEY_2
        ).map { it.trim() }.filter { it.isNotBlank() }.distinct()
        val keyManager = GeminiKeyManager(apiKeys)
        val requestGate = GeminiRequestGate(context = applicationContext)
        val visionAnalyzer = GeminiVisionAnalyzer(keyManager, requestGate)
        viewModel = ViewModelProvider(this, MainViewModel.Factory(
            cameraSystemManager, 
            frameProcessor, 
            visionAnalyzer,
            settingsManager,
            applicationContext,
            requestGate
        ))[MainViewModel::class.java]
        
        viewModel.updateHardwareReferences(cameraSystemManager, frameProcessor)
        cameraSystemManager.start(this)
        
        enableEdgeToEdge()
        setContent {
            MyApplicationTheme {
                AppNavigation(viewModel)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::activityCameraManager.isInitialized) {
            activityCameraManager.destroy()
        }
        if (::activityFrameProcessor.isInitialized) {
            activityFrameProcessor.destroy()
        }
    }
}

@Composable
fun AppNavigation(viewModel: MainViewModel) {
    val backStack = rememberNavBackStack(DashboardRoute)
    
    NavDisplay(
        backStack = backStack
    ) { key ->
        when (key) {
            is DashboardRoute -> NavEntry(
                key = key,
                content = { _ -> MainScreen(viewModel) }
            )
            else -> error("Unknown key: $key")
        }
    }
}

@OptIn(ExperimentalPermissionsApi::class, ExperimentalMaterial3AdaptiveApi::class, ExperimentalMaterial3Api::class)
@Composable
fun MainScreen(viewModel: MainViewModel) {
    val permissionsState = rememberMultiplePermissionsState(
        permissions = listOf(
            Manifest.permission.RECORD_AUDIO,
            Manifest.permission.CAMERA
        )
    )

    LaunchedEffect(Unit) {
        permissionsState.launchMultiplePermissionRequest()
    }

    val cameraManager = viewModel.cameraSystemManager
    DisposableEffect(cameraManager) {
        Log.d("BEYOND_SIGHT", "MainScreen composed")
        onDispose {
            Log.d("BEYOND_SIGHT", "MainScreen disposed")
        }
    }

    val navigator = rememberListDetailPaneScaffoldNavigator<Nothing>()

    Scaffold(
        modifier = Modifier.fillMaxSize(),
        topBar = {
            CenterAlignedTopAppBar(
                title = {
                    Text(
                        "BEYOND SIGHT",
                        fontWeight = FontWeight.Black,
                        letterSpacing = 2.sp
                    )
                },
                colors = TopAppBarDefaults.centerAlignedTopAppBarColors(
                    containerColor = MaterialTheme.colorScheme.surface,
                    titleContentColor = MaterialTheme.colorScheme.primary
                )
            )
        },
        bottomBar = {
            val isDebugEnabled by viewModel.isDebugModeEnabled.collectAsState()
            if (permissionsState.allPermissionsGranted && !isDebugEnabled) {
                Surface(
                    color = MaterialTheme.colorScheme.surface,
                    tonalElevation = 6.dp
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .navigationBarsPadding(),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        ControlPanel(viewModel)
                        StatusFooter(viewModel)
                    }
                }
            }
        }
    ) { innerPadding ->
        Box(modifier = Modifier.padding(innerPadding).fillMaxSize()) {
            if (permissionsState.allPermissionsGranted) {
                ListDetailPaneScaffold(
                    directive = navigator.scaffoldDirective,
                    value = navigator.scaffoldValue,
                    listPane = {
                        AnimatedPane {
                            DashboardContent(viewModel)
                        }
                    },
                    detailPane = {
                        AnimatedPane {
                            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                                Text("Select an item for details")
                            }
                        }
                    }
                )
                
                DebugOverlay(viewModel)
            } else {
                PermissionDeniedSection {
                    permissionsState.launchMultiplePermissionRequest()
                }
            }
        }
    }
}

@Composable
fun TtsWarningSection(viewModel: MainViewModel) {
    val status by viewModel.ttsLanguageStatus.collectAsState()
    val language by viewModel.selectedLanguage.collectAsState()

    if (status == com.example.myapplication.voice.TtsManager.LanguageStatus.UNSUPPORTED) {
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 8.dp),
            color = MaterialTheme.colorScheme.errorContainer,
            shape = MaterialTheme.shapes.medium
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Text(
                    text = "TTS Language Unsupported",
                    style = MaterialTheme.typography.titleSmall,
                    color = MaterialTheme.colorScheme.onErrorContainer,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = "The selected language (${language.displayName}) is not available in your TTS engine. Please download it in settings.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onErrorContainer
                )
                Spacer(modifier = Modifier.height(8.dp))
                Button(
                    onClick = { viewModel.openTtsSettings() },
                    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error)
                ) {
                    Text("OPEN TTS SETTINGS")
                }
            }
        }
    }
}

@Composable
fun DashboardContent(viewModel: MainViewModel) {
    val scrollState = rememberScrollState()
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(scrollState),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        HardwareStatusBar(viewModel)
        CameraAndAnalysisSection(viewModel)
        TtsWarningSection(viewModel)
        StatusHeader(viewModel)
        RoadIntelligenceCard(viewModel)
        AlertDisplay(viewModel)
        Spacer(modifier = Modifier.height(12.dp))
    }
}

@Composable
fun RoadIntelligenceCard(viewModel: MainViewModel) {
    val roadResult by viewModel.roadIntelligenceResult.collectAsState()

    AnimatedVisibility(
        visible = roadResult != null,
        enter = fadeIn(),
        exit = fadeOut()
    ) {
        roadResult?.let { result ->
            val safetyColor = when (result.pathSafety) {
                PathSafety.SAFE -> Color(0xFF4CAF50)
                PathSafety.CAUTION -> Color(0xFFFFC107)
                PathSafety.UNSAFE -> Color(0xFFF44336)
                else -> Color.Gray
            }

            val safetyIcon = when (result.pathSafety) {
                PathSafety.SAFE -> Icons.Rounded.CheckCircle
                PathSafety.CAUTION -> Icons.Rounded.Warning
                PathSafety.UNSAFE -> Icons.Rounded.Dangerous
                else -> Icons.AutoMirrored.Rounded.Help
            }

            Card(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 8.dp)
                    .semantics(mergeDescendants = true) {
                        contentDescription = "Road Intelligence: ${result.pathSafety.name} path, " +
                            "${result.roadState.name.replace("_", " ")}, " +
                            "${result.intersectionType.name.replace("_", " ")}, " +
                            "${(result.confidence * 100).toInt()}% confidence"
                    },
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                elevation = CardDefaults.cardElevation(defaultElevation = 2.dp),
                shape = MaterialTheme.shapes.extraLarge
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Box(
                        modifier = Modifier
                            .size(56.dp)
                            .background(safetyColor.copy(alpha = 0.1f), androidx.compose.foundation.shape.CircleShape),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = safetyIcon,
                            contentDescription = null,
                            tint = safetyColor,
                            modifier = Modifier.size(32.dp)
                        )
                    }

                    Spacer(Modifier.width(16.dp))

                    Column(modifier = Modifier.weight(1f)) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = result.pathSafety.name,
                                style = MaterialTheme.typography.titleLarge,
                                fontWeight = FontWeight.Black,
                                color = safetyColor
                            )
                            Text(
                                text = "${(result.confidence * 100).toInt()}% Conf.",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }

                        Row(modifier = Modifier.padding(top = 4.dp)) {
                            RoadDetailChip(
                                icon = Icons.Rounded.Navigation,
                                label = result.roadState.name.replace("_", " "),
                                contentDescription = "Road type: ${result.roadState.name}"
                            )
                            Spacer(Modifier.width(8.dp))
                            RoadDetailChip(
                                icon = Icons.AutoMirrored.Rounded.AltRoute,
                                label = result.intersectionType.name.replace("_", " "),
                                contentDescription = "Intersection: ${result.intersectionType.name}"
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun RoadDetailChip(icon: androidx.compose.ui.graphics.vector.ImageVector, label: String, contentDescription: String) {
    Surface(
        color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.5f),
        shape = MaterialTheme.shapes.small,
        modifier = Modifier.semantics { this.contentDescription = contentDescription }
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = null, modifier = Modifier.size(14.dp), tint = MaterialTheme.colorScheme.onSecondaryContainer)
            Spacer(Modifier.width(4.dp))
            Text(label, style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onSecondaryContainer)
        }
    }
}

@Composable
fun HardwareStatusBar(viewModel: MainViewModel) {
    val activeCamera by viewModel.cameraSystemManager.activeSource.collectAsState()
    val micSource by viewModel.microphoneSource.collectAsState()
    val language by viewModel.selectedLanguage.collectAsState()
    val isNarrating by viewModel.isContinuousNarrationEnabled.collectAsState()

    Surface(
        color = MaterialTheme.colorScheme.surfaceVariant,
        tonalElevation = 2.dp,
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            StatusItem(
                icon = Icons.Rounded.CameraAlt,
                label = "CAMERA",
                value = if (activeCamera == CameraSource.USB) "USB" else "Phone",
                color = if (activeCamera == CameraSource.USB) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant
            )
            
            if (isNarrating) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        modifier = Modifier
                            .size(8.dp)
                            .background(Color.Red, androidx.compose.foundation.shape.CircleShape)
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(
                        "NARRATING",
                        style = MaterialTheme.typography.labelSmall,
                        color = Color.Red,
                        fontWeight = FontWeight.Black
                    )
                }
            }

            StatusItem(
                icon = Icons.Rounded.Mic,
                label = "MIC",
                value = if (micSource == MicrophoneSource.EXTERNAL) "External" else "Phone",
                color = if (micSource == MicrophoneSource.EXTERNAL) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant
            )
            StatusItem(
                icon = Icons.Rounded.Language,
                label = "LANG",
                value = language.displayName,
                color = MaterialTheme.colorScheme.primary
            )
        }
    }
}

@Composable
fun StatusItem(icon: androidx.compose.ui.graphics.vector.ImageVector, label: String, value: String, color: Color) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        androidx.compose.material3.Icon(
            imageVector = icon,
            contentDescription = null,
            modifier = Modifier.size(16.dp),
            tint = color
        )
        Spacer(Modifier.width(4.dp))
        Column {
            Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.6f), fontWeight = FontWeight.Bold)
            Text(value, style = MaterialTheme.typography.labelMedium, color = color, fontWeight = FontWeight.Black)
        }
    }
}

@Composable
fun StatusHeader(viewModel: MainViewModel) {
    val metrics by viewModel.debugMetrics.collectAsState()
    val selectedLanguage by viewModel.selectedLanguage.collectAsState()
    var showLanguageDialog by remember { mutableStateOf(false) }

    if (showLanguageDialog) {
        LanguageSelectionDialog(
            currentLanguage = selectedLanguage,
            onLanguageSelected = { 
                viewModel.updateLanguage(it)
                showLanguageDialog = false
            },
            onDismiss = { showLanguageDialog = false }
        )
    }

    val systemReady = metrics.cameraState == CameraState.READY && 
                     metrics.networkState != NetworkState.OFFLINE
    
    val statusTitle = if (systemReady) "System Ready" else "System Initializing..."
    val statusColor = if (systemReady) Color.Green else Color.Yellow

    Card(
        modifier = Modifier
            .fillMaxWidth()
            .padding(16.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
        elevation = CardDefaults.cardElevation(defaultElevation = 4.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
            Column {
                Text(
                    text = statusTitle,
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    color = statusColor
                )
                Row(verticalAlignment = Alignment.CenterVertically) {
                    androidx.compose.material3.Icon(
                        Icons.Rounded.Bluetooth,
                        contentDescription = null,
                        modifier = Modifier.size(16.dp),
                        tint = if (metrics.bluetoothStatus == "Enabled") Color.Green else Color.Gray
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(text = "BT: ${metrics.bluetoothStatus}", style = MaterialTheme.typography.bodySmall)
                    Spacer(Modifier.width(16.dp))
                    androidx.compose.material3.Icon(
                        Icons.Rounded.Wifi,
                        contentDescription = null,
                        modifier = Modifier.size(16.dp),
                        tint = if (metrics.networkState != NetworkState.OFFLINE) Color.Green else Color.Red
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(text = "Net: ${metrics.networkStatus}", style = MaterialTheme.typography.bodySmall)
                }
            }
            
            Row {
                IconButton(onClick = { showLanguageDialog = true }) {
                    androidx.compose.material3.Icon(
                        imageVector = Icons.Rounded.Translate,
                        contentDescription = "Change Language",
                        tint = MaterialTheme.colorScheme.primary
                    )
                }
                
                val isDebugEnabled by viewModel.isDebugModeEnabled.collectAsState()
                IconButton(onClick = { viewModel.toggleDebugMode() }) {
                    androidx.compose.material3.Icon(
                        imageVector = if (isDebugEnabled) Icons.Rounded.BugReport else Icons.Rounded.Settings,
                        contentDescription = "Toggle Debug Mode",
                        tint = if (isDebugEnabled) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary
                    )
                }
            }
            }
            
            Spacer(modifier = Modifier.height(12.dp))
            HorizontalDivider(color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.2f))
            Spacer(modifier = Modifier.height(8.dp))
            val currentMode by viewModel.currentMode.collectAsState()
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceEvenly
            ) {
                AppMode.values().forEach { mode ->
                    val isSelected = currentMode == mode
                    FilterChip(
                        selected = isSelected,
                        onClick = {
                            if (mode == AppMode.TRANSLATE) {
                                showLanguageDialog = true
                            }
                            viewModel.setMode(mode)
                        },
                        label = { Text(mode.name, fontWeight = FontWeight.Bold) },
                        leadingIcon = {
                            val icon = when (mode) {
                                AppMode.SEE -> Icons.Rounded.Visibility
                                AppMode.HEAR -> Icons.Rounded.Mic
                                AppMode.TRANSLATE -> Icons.Rounded.Translate
                            }
                            Icon(icon, contentDescription = null, modifier = Modifier.size(16.dp))
                        }
                    )
                }
            }
        }
    }
}

@Composable
fun LanguageSelectionDialog(
    currentLanguage: AppLanguage,
    onLanguageSelected: (AppLanguage) -> Unit,
    onDismiss: () -> Unit
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Select Language", fontWeight = FontWeight.Bold) },
        text = {
            Column {
                AppLanguage.values().forEach { language ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 4.dp)
                            .background(
                                if (language == currentLanguage) MaterialTheme.colorScheme.primaryContainer 
                                else Color.Transparent,
                                MaterialTheme.shapes.medium
                            )
                            .clickable { onLanguageSelected(language) }
                            .padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        RadioButton(
                            selected = (language == currentLanguage),
                            onClick = { onLanguageSelected(language) }
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = language.displayName,
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = if (language == currentLanguage) FontWeight.Bold else FontWeight.Normal
                        )
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) {
                Text("CANCEL")
            }
        }
    )
}

@Composable
fun AlertDisplay(viewModel: MainViewModel) {
    val lastAlert by viewModel.lastAlert.collectAsState()
    
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 8.dp),
        color = MaterialTheme.colorScheme.errorContainer,
        shape = MaterialTheme.shapes.large,
        tonalElevation = 8.dp
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Text(
                text = "LAST ALERT",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onErrorContainer,
                fontWeight = FontWeight.Black
            )
            Text(
                text = lastAlert,
                style = MaterialTheme.typography.headlineSmall,
                color = MaterialTheme.colorScheme.onErrorContainer,
                fontWeight = FontWeight.Bold,
                modifier = Modifier.semantics { contentDescription = "Last alert: $lastAlert" }
            )
        }
    }
}

@Composable
fun ControlPanel(viewModel: MainViewModel) {
    val isListening by viewModel.isListening.collectAsState()

    Row(
        modifier = Modifier
            .padding(horizontal = 16.dp, vertical = 8.dp)
            .fillMaxWidth(),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically
    ) {
        LargeFloatingActionButton(
            onClick = { viewModel.describeEnvironment() },
            containerColor = MaterialTheme.colorScheme.primaryContainer,
            contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
            modifier = Modifier
                .semantics { contentDescription = "Describe Environment" }
                .padding(horizontal = 8.dp)
        ) {
            Row(modifier = Modifier.padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.Visibility, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text("DESCRIBE", fontWeight = FontWeight.ExtraBold, fontSize = 18.sp)
            }
        }
        
        LargeFloatingActionButton(
            onClick = { viewModel.toggleSpeechRecognition() },
            containerColor = if (isListening) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.secondaryContainer,
            contentColor = if (isListening) MaterialTheme.colorScheme.onError else MaterialTheme.colorScheme.onSecondaryContainer,
            modifier = Modifier
                .semantics { contentDescription = if (isListening) "Turn Microphone Off" else "Turn Microphone On" }
                .padding(horizontal = 8.dp)
        ) {
            Icon(
                imageVector = if (isListening) Icons.Rounded.MicOff else Icons.Rounded.Mic,
                contentDescription = null,
                modifier = Modifier.size(36.dp)
            )
        }
    }
}

@Composable
fun CameraAndAnalysisSection(viewModel: MainViewModel) {
    val activeSource by viewModel.cameraSystemManager.activeSource.collectAsState()
    val usbStatus by viewModel.cameraSystemManager.usbCameraManager.connectionStatus.collectAsState()
    val analysisResult by viewModel.analysisResult.collectAsState()
    val isAnalyzing by viewModel.isAnalyzing.collectAsState()
    val error by viewModel.error.collectAsState()

    Box(
        modifier = Modifier
            .height(300.dp)
            .fillMaxWidth()
            .padding(16.dp)
            .background(Color.Black, MaterialTheme.shapes.large),
        contentAlignment = Alignment.Center
    ) {
        if (activeSource == CameraSource.USB && usbStatus is UsbCameraManager.ConnectionStatus.Connected) {
            CameraPreview((usbStatus as UsbCameraManager.ConnectionStatus.Connected).camera)
        } else {
            PhoneCameraPreview(viewModel.cameraSystemManager)
        }

        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.TopStart) {
            Surface(
                color = Color.Black.copy(alpha = 0.6f),
                shape = MaterialTheme.shapes.small,
                modifier = Modifier.padding(8.dp)
            ) {
                Text(
                    text = "CAMERA: ${if (activeSource == CameraSource.USB) "USB Camera" else "Phone Camera"}",
                    color = Color.White,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold
                )
            }
        }
        
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.BottomCenter) {
            AnalysisOverlay(analysisResult, isAnalyzing, error)
        }
    }
}

@Composable
fun PhoneCameraPreview(cameraSystemManager: CameraSystemManager) {
    AndroidView(
        factory = { ctx ->
            androidx.camera.view.PreviewView(ctx).apply {
                cameraSystemManager.setPreviewView(this)
            }
        },
        modifier = Modifier.fillMaxSize()
    )
}

@Composable
fun AnalysisOverlay(result: VisionAnalysisResult?, isAnalyzing: Boolean, error: String?) {
    val statusText = error ?: if (isAnalyzing) "ANALYZING" else "READY"
    val statusColor = when {
        error?.contains("PAUSED", ignoreCase = true) == true -> Color.Yellow
        error?.contains("ERROR", ignoreCase = true) == true -> Color.Red
        isAnalyzing -> Color.Cyan
        else -> Color.Green
    }

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .padding(8.dp),
        color = Color.Black.copy(alpha = 0.6f),
        shape = MaterialTheme.shapes.medium
    ) {
        Row(
            modifier = Modifier.padding(8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = "AI VISION",
                    color = Color.White,
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold
                )
                Spacer(Modifier.width(8.dp))
                if (isAnalyzing) {
                    CircularProgressIndicator(modifier = Modifier.size(12.dp), strokeWidth = 2.dp, color = Color.Cyan)
                } else {
                    Box(modifier = Modifier.size(8.dp).background(statusColor, androidx.compose.foundation.shape.CircleShape))
                }
            }
            
            Text(
                text = statusText.uppercase(), 
                color = statusColor, 
                style = MaterialTheme.typography.labelSmall, 
                fontWeight = FontWeight.Bold,
                modifier = Modifier.padding(start = 8.dp)
            )
        }
    }
}

@Composable
fun DebugOverlay(viewModel: MainViewModel) {
    val isEnabled by viewModel.isDebugModeEnabled.collectAsState()
    val metrics by viewModel.debugMetrics.collectAsState()
    val scrollState = androidx.compose.foundation.rememberScrollState()
    
    AnimatedVisibility(
        visible = isEnabled,
        enter = fadeIn(),
        exit = fadeOut()
    ) {
        Surface(
            modifier = Modifier
                .fillMaxSize()
                .padding(16.dp),
            color = Color.Black.copy(alpha = 0.92f),
            shape = MaterialTheme.shapes.large
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(16.dp)
                    .verticalScroll(scrollState)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column {
                        Text(
                            "DEBUG CONSOLE",
                            color = Color.Green,
                            style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.Black
                        )
                        Text(
                            "BUILD: 2026-10-20-14:30 PRODUCTION-V2.3",
                            color = Color.Yellow,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    IconButton(onClick = { viewModel.toggleDebugMode() }) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close Debug Console", tint = Color.White)
                    }
                }
                
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    val isNarrating by viewModel.isContinuousNarrationEnabled.collectAsState()
                    Text("Continuous Description", style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Bold, color = Color.White)
                    Switch(
                        checked = isNarrating,
                        onCheckedChange = { viewModel.toggleContinuousNarration() }
                    )
                }

                Spacer(modifier = Modifier.height(8.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    val currentFps by viewModel.aiFps.collectAsState()
                    Text("AI FPS", style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Bold, color = Color.White)
                    Row {
                        listOf(1f, 2f, 3f, 5f).forEach { fps ->
                            val isSelected = currentFps == fps
                            Surface(
                                modifier = Modifier
                                    .padding(horizontal = 4.dp)
                                    .clickable { viewModel.updateAiFps(fps) },
                                color = if (isSelected) Color.Green else Color.Gray.copy(alpha = 0.3f),
                                shape = MaterialTheme.shapes.small
                            ) {
                                Text(
                                    text = fps.toInt().toString(),
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                                    color = if (isSelected) Color.Black else Color.White,
                                    fontWeight = FontWeight.Bold
                                )
                            }
                        }
                    }
                }

                val currentFps by viewModel.aiFps.collectAsState()
                if (currentFps >= 5f) {
                    Text(
                        "Note: Higher FPS may exceed free-tier API limits and cause pauses.",
                        color = Color.Yellow,
                        style = MaterialTheme.typography.labelSmall,
                        modifier = Modifier.padding(top = 4.dp)
                    )
                }

                Spacer(modifier = Modifier.height(16.dp))
                
                val debugMetrics by viewModel.debugMetrics.collectAsState()
                DebugRow("USB Camera FPS", "%.1f".format(debugMetrics.cameraFps), Color.Cyan)
                DebugRow("AI Processing FPS", "%.1f".format(metrics.aiFps), Color.Cyan)
                DebugRow("AI Latency", "${metrics.aiLatency} ms", if (metrics.aiLatency > 1000) Color.Red else Color.Green)
                DebugRow("Local Analysis Latency", "${metrics.localAnalysisLatency} ms", Color.Cyan)
                DebugRow("Dropped Frames", "${metrics.droppedFrames}", if (metrics.droppedFrames > 0) Color.Yellow else Color.White)
                DebugRow("API calls / min", "${metrics.apiCallsThisMinute} / ${metrics.rateLimitCap}", if (metrics.apiCallsThisMinute >= metrics.rateLimitCap) Color.Yellow else Color.Green)
                
                Spacer(modifier = Modifier.height(12.dp))
                Text("PIPELINE COUNTERS (ML-KIT)", color = Color.Yellow, style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.Bold)
                HorizontalDivider(color = Color.Yellow.copy(alpha = 0.3f))
                DebugRow("A: Frames In", "${metrics.stageAFramesIn}", Color.White)
                DebugRow("B: Detector Invocations", "${metrics.stageBDetectorInvocations}", Color.White)
                DebugRow("C: Raw Detections", "${metrics.stageCRawDetections}", Color.Cyan)
                DebugRow("D: After Conf Filter", "${metrics.stageDAfterConfFilter}", Color.Cyan)
                DebugRow("E: After Coord Transform", "${metrics.stageEAfterCoordTransform}", Color.Cyan)
                DebugRow("F: Tracker Tracks", "${metrics.stageFTrackerTracks}", Color.Green)
                DebugRow("G: UI Counter Reads", "${metrics.stageGUIReads}", Color.Green)

                Spacer(modifier = Modifier.height(16.dp))
                Text("SYSTEM STATE", color = Color.Cyan, style = MaterialTheme.typography.labelMedium)
                HorizontalDivider(color = Color.Cyan.copy(alpha = 0.3f))
                DebugRow("App Mode", metrics.currentMode.name, Color.Cyan)
                DebugRow("Audio Output", metrics.audioOutputDevice, if (metrics.isBluetoothConnected) Color.Green else Color.White)
                DebugRow("Camera State", metrics.cameraState.name, if (metrics.cameraState == CameraState.READY) Color.Green else Color.Red)
                DebugRow("AI State", metrics.aiState.name, when(metrics.aiState) {
                    AiState.SUCCESS -> Color.Green
                    AiState.ANALYZING -> Color.Cyan
                    AiState.RATE_LIMITED -> Color.Yellow
                    AiState.IDLE -> Color.White
                    else -> Color.Red
                })
                DebugRow("Network State", metrics.networkState.name, if (metrics.networkState != NetworkState.OFFLINE) Color.Green else Color.Red)
                
                val roadResult by viewModel.roadIntelligenceResult.collectAsState()
                roadResult?.let {
                    Spacer(modifier = Modifier.height(8.dp))
                    Text("ROAD INTELLIGENCE", color = Color.Magenta, style = MaterialTheme.typography.labelMedium)
                    HorizontalDivider(color = Color.Magenta.copy(alpha = 0.3f))
                    DebugRow("Road State", it.roadState.name, Color.White)
                    DebugRow("Road Confidence", "%.1f%%".format(it.confidence * 100), Color.White)
                    DebugRow("Path Safety", it.pathSafety.name, when(it.pathSafety) {
                        PathSafety.SAFE -> Color.Green
                        PathSafety.CAUTION -> Color.Yellow
                        PathSafety.UNSAFE -> Color.Red
                        else -> Color.Gray
                    })
                }

                val lastTime = if (metrics.lastAiTimestamp > 0) {
                    DateFormat.format("HH:mm:ss", metrics.lastAiTimestamp).toString()
                } else "None"
                DebugRow("Last AI Success", lastTime, Color.White)
                DebugRow("Last AI Error", metrics.lastAiError, if (metrics.lastAiError == "None") Color.Gray else Color.Red)

                Log.d("[BS][UI]", "TRACKED_OBJECTS=${metrics.objectCount}")
                DebugRow("Tracked Objects", "${metrics.objectCount}", Color.Green)
                
                val isNarrating by viewModel.isContinuousNarrationEnabled.collectAsState()
                if (isNarrating) {
                    Spacer(modifier = Modifier.height(8.dp))
                    Text("CONTINUOUS NARRATION", color = Color.Cyan, style = MaterialTheme.typography.labelMedium)
                    HorizontalDivider(color = Color.Cyan.copy(alpha = 0.3f))
                    DebugRow("Last Narration", metrics.lastNarrationText, Color.White)
                    DebugRow("Narration Source", metrics.narrationSource, when (metrics.narrationSource) {
                        "GEMINI" -> Color.Cyan
                        "ML_KIT" -> Color.Green
                        "LOCAL_ROAD" -> Color.Yellow
                        else -> Color.Gray
                    })
                    DebugRow("Time Since Last", metrics.timeSinceLastNarration, Color.White)
                    DebugRow("Frames Skipped", "${metrics.framesSkipped}", Color.White)
                }
                
                Spacer(modifier = Modifier.height(16.dp))
                Text("HARDWARE STATUS", color = Color.Yellow, style = MaterialTheme.typography.labelMedium)
                HorizontalDivider(color = Color.Yellow.copy(alpha = 0.3f))
                Spacer(modifier = Modifier.height(8.dp))
                
                val ttsColor = when (metrics.ttsStatus) {
                    "Speaking", "Ready" -> Color.Green
                    "Initializing" -> Color.Yellow
                    else -> Color.Red
                }
                DebugRow("TTS Status", metrics.ttsStatus, ttsColor)
                DebugRow("Mic", metrics.micStatus, Color.White)
                DebugRow("Bluetooth", metrics.bluetoothStatus, Color.White)
                DebugRow("Network", metrics.networkStatus, Color.White)
            }
        }
    }
}

@Composable
fun DebugRow(label: String, value: String, valueColor: Color) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(text = label, color = Color.Gray, style = MaterialTheme.typography.bodyMedium)
        Text(text = value, color = valueColor, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Bold)
    }
}

@Composable
fun StatusFooter(viewModel: MainViewModel) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f)
    ) {
        Text(
            text = "BEYOND SIGHT • See • Hear • Translate • v1.2.0",
            modifier = Modifier.padding(8.dp).fillMaxWidth(),
            textAlign = androidx.compose.ui.text.style.TextAlign.Center,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

@Composable
fun CameraPreview(camera: com.jiangdg.ausbc.MultiCameraClient.ICamera) {
    AndroidView(
        factory = { ctx ->
            AspectRatioTextureView(ctx).apply {
                camera.openCamera(this)
            }
        },
        modifier = Modifier.fillMaxSize(),
        update = { }
    )
}

@Composable
fun PermissionDeniedSection(onRequestPermission: () -> Unit) {
    Column(
        modifier = Modifier.fillMaxSize().padding(32.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Icon(
            imageVector = Icons.Rounded.Warning, 
            contentDescription = null, 
            modifier = Modifier.size(64.dp), 
            tint = MaterialTheme.colorScheme.error
        )
        Spacer(modifier = Modifier.height(16.dp))
        Text(
            "Permissions Required",
            style = MaterialTheme.typography.headlineMedium,
            fontWeight = FontWeight.Bold
        )
        Text(
            "This app needs camera and microphone access to assist you with vision.",
            textAlign = androidx.compose.ui.text.style.TextAlign.Center,
            modifier = Modifier.padding(vertical = 16.dp)
        )
        Button(
            onClick = onRequestPermission,
            modifier = Modifier.fillMaxWidth().height(56.dp)
        ) {
            Text("GRANT PERMISSIONS")
        }
    }
}
