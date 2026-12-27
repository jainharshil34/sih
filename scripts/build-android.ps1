param(
    [string]$Sdk = $env:ANDROID_HOME,
    [string]$Python = '.venv-sih/Scripts/python.exe',
    [string]$Ndk = $env:ANDROID_NDK_HOME,
    [string]$MotionHeads,
    [ValidateSet('NavResilient-debug.apk', 'NavResilient-field-test.apk', 'NavResilient-native-field-test.apk')]
    [string]$OutputName = 'NavResilient-debug.apk'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if (!$Sdk) { $Sdk = 'build/android-sdk' }
    $Sdk = (Resolve-Path -LiteralPath $Sdk).Path
    $tool = Join-Path $Sdk 'build-tools/35.0.0'
    $platform = Join-Path $Sdk 'platforms/android-35/android.jar'
    if (!(Test-Path -LiteralPath $platform)) { throw 'Install platform android-35 and build-tools 35.0.0 first.' }
    if (!$Ndk) {
        $Ndk = Get-ChildItem -LiteralPath (Join-Path $Sdk 'ndk') -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
    }
    if (!$Ndk) { throw 'Install Android NDK r27 or later in the SDK, or pass -Ndk.' }
    $clang = Join-Path $Ndk 'toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe'
    if (!(Test-Path -LiteralPath $clang)) { throw 'The Android NDK host compiler is missing.' }
    $jdk = $env:JAVA_HOME
    if (!$jdk) {
        $oldAction = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $settings = & java -XshowSettings:properties -version 2>&1
        $ErrorActionPreference = $oldAction
        $line = $settings | ForEach-Object { $_.ToString() } | Where-Object { $_ -match '^\s+java.home = ' } | Select-Object -First 1
        if (!$line) { throw 'Set JAVA_HOME to a JDK installation.' }
        $jdk = ($line -split ' = ', 2)[1].Trim()
    }
    $javac = Join-Path $jdk 'bin/javac.exe'
    $archive = Join-Path $jdk 'bin/jar.exe'
    if (!(Test-Path -LiteralPath $javac) -or !(Test-Path -LiteralPath $archive)) { throw 'JAVA_HOME must point to a full JDK.' }
    $target = 'build/android'
    $classes = Join-Path $target 'class'
    $dex = Join-Path $target 'dex'
    $assets = Join-Path $target 'assets'
    $nativePackage = Join-Path $target 'package'
    New-Item -ItemType Directory -Force -Path $target,$classes,$dex,$assets | Out-Null
    $assetArguments = @('--out', $assets)
    if ($MotionHeads) { $assetArguments += @('--motion-heads', $MotionHeads) }
    & $Python -B -m scripts.prepare_android @assetArguments
    if ($LASTEXITCODE) { throw 'Android asset export failed' }
    $abis = @{ 'arm64-v8a' = 'aarch64-linux-android'; 'armeabi-v7a' = 'armv7a-linux-androideabi';
               'x86_64' = 'x86_64-linux-android'; 'x86' = 'i686-linux-android' }
    foreach ($abi in $abis.Keys) {
        $destination = Join-Path $nativePackage "lib/$abi"
        New-Item -ItemType Directory -Force -Path $destination | Out-Null
        $triple = $abis[$abi] + '24'
        & $clang "--target=$triple" -std=c++17 -O3 -DNDEBUG -fPIC -shared -static-libstdc++ `
            '-Wl,-z,max-page-size=16384' '-Wl,--no-undefined' '-Wl,-soname,libnavresilient_core.so' `
            -I native/include native/src/navigation.cpp native/src/assets.cpp native/src/android.cpp `
            -o (Join-Path $destination 'libnavresilient_core.so')
        if ($LASTEXITCODE) { throw "Native Android compilation failed for $abi" }
    }
    $sources = @(Get-ChildItem android/core/src/main/java,android/app/src/main/java -Recurse -Filter '*.java' |
                 Select-Object -ExpandProperty FullName)
    & $javac -encoding UTF-8 --release 8 -classpath $platform -d $classes @sources
    if ($LASTEXITCODE) { throw 'Java compilation failed' }
    $classJar = Join-Path $target 'classes.jar'
    & $archive cf $classJar -C $classes .
    if ($LASTEXITCODE) { throw 'Java archive failed' }
    & (Join-Path $tool 'd8.bat') --min-api 24 --lib $platform --output $dex $classJar
    if ($LASTEXITCODE) { throw 'DEX generation failed' }
    $base = Join-Path $target 'unsigned.apk'
    & (Join-Path $tool 'aapt2.exe') link -I $platform --manifest android/app/src/main/AndroidManifest.xml -A $assets -o $base
    if ($LASTEXITCODE) { throw 'Android package generation failed' }
    & $archive uf $base -C $dex classes.dex
    if ($LASTEXITCODE) { throw 'DEX packaging failed' }
    & $archive uf $base -C $nativePackage lib
    if ($LASTEXITCODE) { throw 'Native Android library packaging failed' }
    $aligned = Join-Path $target 'aligned.apk'
    & (Join-Path $tool 'zipalign.exe') -f -P 16 4 $base $aligned
    if ($LASTEXITCODE) { throw 'APK alignment failed' }
    $key = Join-Path $target 'local-debug.keystore'
    if (!(Test-Path -LiteralPath $key)) {
        $keytool = Join-Path $jdk 'bin/keytool.exe'
        & $keytool -genkeypair -keystore $key -storepass android -keypass android -alias navresilientdebug `
            -keyalg RSA -keysize 2048 -validity 10000 -dname 'CN=NavResilient Local Debug'
        if ($LASTEXITCODE) { throw 'Local debug signing key creation failed' }
    }
    $apk = Join-Path $target $OutputName
    $pending = Join-Path $target 'NavResilient-pending.apk'
    $signer = Join-Path $tool 'apksigner.bat'
    & $signer sign --ks $key --ks-pass pass:android --key-pass pass:android --out $pending $aligned
    if ($LASTEXITCODE) { throw 'APK signing failed' }
    & $signer verify --min-sdk-version 24 --verbose $pending
    if ($LASTEXITCODE) { throw 'APK signature verification failed' }
    Move-Item -Force -LiteralPath $pending -Destination $apk
    Get-Item -LiteralPath $apk | Select-Object FullName,Length
} finally {
    Pop-Location
}
