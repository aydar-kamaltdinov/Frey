plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// The Rust core (../core) is built with cargo-ndk into a generated jniLibs folder
val rustJniLibs = layout.buildDirectory.dir("rustJniLibs")
val coreDirectory = rootProject.file("../core")

// libadrenotools (BSD-2, github.com/bylaws/libadrenotools): loads a chosen Vulkan driver (a
// Turnip build) through Android's own Vulkan loader, which alone gives a window swapchain. Not
// part of the repository: fetched at these commits next to it (frey-target/deps) and built with
// the NDK into its own jniLibs folder (as in Loki)
val adrenotoolsCommit = "8fae8ce254dfc1344527e05301e43f37dea2df80"
val linkernsbypassCommit = "aa3975893d83ef1bc84c321ec60c65fbf1287887"
val depsDirectory = rootProject.file("../../frey-target/deps")
val adrenotoolsJniLibs = layout.buildDirectory.dir("adrenotoolsJniLibs")

android {
    namespace = "dev.frey.emu"
    compileSdk = 35
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "dev.frey.emu"
        minSdk = 29
        targetSdk = 35
        versionCode = 115
        versionName = "0.0.114"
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
    sourceSets["main"].jniLibs.srcDir(adrenotoolsJniLibs)

    // libadrenotools' hooks must lie in the app's native library folder as files
    packaging {
        jniLibs.useLegacyPackaging = true
    }
}

val buildAdrenotools by tasks.registering(Exec::class) {
    description = "Fetches libadrenotools at a fixed commit and builds it and its hooks for arm64-v8a"
    outputs.dir(adrenotoolsJniLibs)
    inputs.property("commit", adrenotoolsCommit)
    val sdk = android.sdkDirectory.absolutePath
    val ndk = android.ndkDirectory.absolutePath
    val source = depsDirectory.resolve("libadrenotools").absolutePath
    val build = depsDirectory.resolve("adrenotools-build").absolutePath
    val out = adrenotoolsJniLibs.get().asFile.resolve("arm64-v8a").absolutePath
    commandLine("sh", "-ec", """
        mkdir -p '${depsDirectory.absolutePath}'
        if [ ! -d '$source/.git' ]; then git clone -q https://github.com/bylaws/libadrenotools.git '$source'; fi
        git -C '$source' fetch -q origin '$adrenotoolsCommit' 2>/dev/null || true
        git -C '$source' checkout -q '$adrenotoolsCommit'
        git -C '$source' submodule update -q --init
        git -C '$source/lib/linkernsbypass' checkout -q '$linkernsbypassCommit'
        cmake='$sdk/cmake/3.31.6/bin'
        "${'$'}cmake/cmake" -S '$source' -B '$build' -G Ninja -DCMAKE_MAKE_PROGRAM="${'$'}cmake/ninja" \
            -DCMAKE_TOOLCHAIN_FILE='$ndk/build/cmake/android.toolchain.cmake' -DANDROID_ABI=arm64-v8a \
            -DANDROID_PLATFORM=android-29 -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release > /dev/null
        "${'$'}cmake/cmake" --build '$build' > /dev/null
        mkdir -p '$out'
        cp '$build/libadrenotools.so' '$build'/src/hook/*.so '$out/'
    """.trimIndent())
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

tasks.named("preBuild") { dependsOn(buildRustCore, buildAdrenotools) }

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
