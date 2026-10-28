plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// The Rust core (../core) is built with cargo-ndk into a generated jniLibs folder
val rustJniLibs = layout.buildDirectory.dir("rustJniLibs")
val coreDirectory = rootProject.file("../core")

android {
    namespace = "dev.frey.emu"
    compileSdk = 35
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "dev.frey.emu"
        minSdk = 29
        targetSdk = 35
        versionCode = 52
        versionName = "0.0.52"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
            // RenderDoc injects its layer only into debuggable apps (as in Loki); the core is
            // native and built optimized either way
            isDebuggable = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
    }

    sourceSets["main"].jniLibs.srcDir(rustJniLibs)
}

val buildRustCore by tasks.registering(Exec::class) {
    description = "Builds libfrey.so from the Rust core for arm64-v8a"
    val cargoHome = "${System.getProperty("user.home")}/.cargo/bin"
    inputs.dir(coreDirectory.resolve("crates"))
    inputs.file(coreDirectory.resolve("Cargo.toml"))
    outputs.dir(rustJniLibs)
    workingDir = coreDirectory
    environment("PATH", "$cargoHome:${System.getenv("PATH")}")
    environment("ANDROID_NDK_HOME", android.ndkDirectory.absolutePath)
    commandLine(listOf(
        "$cargoHome/cargo", "ndk",
        "--target", "arm64-v8a",
        "--platform", "29",
        "--output-dir", rustJniLibs.get().asFile.absolutePath,
        // libhardware.so too: user-chosen Vulkan drivers link it (frey-hardware-stub)
        "build", "--release", "--package", "frey-jni", "--package", "frey-hardware-stub",
    ))
}

tasks.named("preBuild") { dependsOn(buildRustCore) }

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.10.01")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.core:core-ktx:1.13.1")
}
