// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

import java.util.Properties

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
// the NDK into its own jniLibs folder
val adrenotoolsCommit = "8fae8ce254dfc1344527e05301e43f37dea2df80"
val linkernsbypassCommit = "aa3975893d83ef1bc84c321ec60c65fbf1287887"
val depsDirectory = rootProject.file("../../frey-target/deps")
val adrenotoolsJniLibs = layout.buildDirectory.dir("adrenotoolsJniLibs")

/** One line of `git` output for the About screen, or "unknown" outside a Git checkout */
fun git(vararg arguments: String): String =
    providers.exec {
        workingDir = rootProject.projectDir
        commandLine("git", *arguments)
        isIgnoreExitValue = true
    }.standardOutput.asText.get().trim().ifEmpty { "unknown" }

// The app's version is the latest Git tag ("major.minor.patch")
val gitTag = git("describe", "--tags", "--abbrev=0")
val versionParts = gitTag.split('.').map { it.toIntOrNull() }
val taggedVersion = versionParts.size == 3 && versionParts.none { it == null }
/** 0.1.0 is 100 and 1.0.0 is 1000: a later tag gives a larger code while the minor number stays
 *  below 10 and the patch number below 100 */
val VERSION_CODE_MAJOR = 1_000
val VERSION_CODE_MINOR = 100
val appVersionCode =
    if (taggedVersion) {
        versionParts[0]!! * VERSION_CODE_MAJOR + versionParts[1]!! * VERSION_CODE_MINOR + versionParts[2]!!
    } else {
        1
    }

// The release key is not part of the repository. Its description (storeFile, storePassword,
// keyAlias, keyPassword) is a properties file named by FREY_SIGNING_PROPERTIES, or the one next
// to the repository; without it a release build is signed with the debug key
val signingPropertiesFile =
    System.getenv("FREY_SIGNING_PROPERTIES")?.let(::File)
        ?: rootProject.file("../../frey-private/signing/frey-release.properties")
val signingProperties =
    if (signingPropertiesFile.isFile) {
        Properties().apply { signingPropertiesFile.inputStream().use(::load) }
    } else {
        null
    }

android {
    namespace = "dev.frey.emu"
    compileSdk = 35
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "dev.frey.emu"
        minSdk = 29
        targetSdk = 35
        versionCode = appVersionCode
        versionName = if (taggedVersion) gitTag else "0.0.0"
        // The source the build was made from: the latest tag and the commit
        buildConfigField("String", "GIT_TAG", "\"$gitTag\"")
        buildConfigField("String", "GIT_COMMIT", "\"${git("rev-parse", "--short", "HEAD")}\"")
    }

    // The in-app picker can switch languages without a Play Store connection.
    bundle.language.enableSplit = false

    signingConfigs {
        if (signingProperties != null) {
            create("release") {
                storeFile = signingPropertiesFile.resolveSibling(signingProperties.getProperty("storeFile"))
                storePassword = signingProperties.getProperty("storePassword")
                keyAlias = signingProperties.getProperty("keyAlias")
                keyPassword = signingProperties.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
            // RenderDoc injects its layer only into debuggable apps; the core is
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
        buildConfig = true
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
    val sharedRam = providers.gradleProperty("sharedRam").orNull.toBoolean()
    inputs.property("sharedRam", sharedRam)
    environment("FREY_TEST_SHARED_RAM", sharedRam.toString())
    inputs.dir(coreDirectory.resolve("crates"))
    inputs.file(coreDirectory.resolve("Cargo.toml"))
    outputs.dir(rustJniLibs)
    workingDir = coreDirectory
    environment("PATH", "$cargoHome:${System.getenv("PATH")}")
    environment("ANDROID_NDK_HOME", android.ndkDirectory.absolutePath)
    environment("CARGO_BUILD_JOBS", "4")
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
    // JVM unit tests (save archives): Android's org.json is a stub there, so the real one
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
    implementation("androidx.core:core-ktx:1.13.1")
}
