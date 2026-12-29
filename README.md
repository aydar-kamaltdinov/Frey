# Frey

An Xbox 360 emulator for Android, written from scratch.

Frey is a project I write in my spare time. Its goal is to let people play good games, and to
keep those games from being lost in the depths of history.

I love playing games, as I hope you do too. And, like you, I want convenient access to the
games I love.

Frey is free of charge: it has no paid version and no features locked behind a payment.

As the author, I also hope that you will only use games you have officially bought. Thank you!

Written with the help of AI (Claude, Gemini, etc.).

---

Эмулятор Xbox 360 для Android, написанный с нуля.

Frey — проект, который я пишу в свободное время. Его цель — дать людям возможность прикоснуться
к хорошим играм и не дать этим играм затеряться в пучине истории.

Я, как, надеюсь, и вы, люблю играть. И мне, как и вам, хочется иметь удобный доступ к любимым
играм.

Frey бесплатен: у него нет платной версии и нет функций, доступных только за деньги.

Как автор, я также надеюсь, что вы будете использовать только те игры, которые официально
купили. Спасибо!

Написано с помощью ИИ (Claude, Gemini и др.).

## Support the author

If you like the project, you can support me:

- Boosty (https://boosty.to/aydar.kamaltdinov)

## Поддержать автора

Если проект вам нравится, вы можете меня поддержать:

- Boosty (https://boosty.to/aydar.kamaltdinov)

<details>
<summary><b>Details (English)</b></summary>

## Status

Frey is at an early stage. Some games start and reach gameplay; expect graphics and sound
glitches, slowdowns and crashes. Development so far has gone through Need for Speed: Most Wanted,
Beyond Good & Evil HD, Gears of War, Fable II and Forza Horizon 2.

What is there:

- **Games**: extracted folders, disc images (GDFX), ZArchive files (`.zar` with `default.xex` at the root), Games on Demand (SVOD) and STFS packages
  (XBLA) are read directly; the library shows titles and covers.
- **CPU**: the Xenon instruction set (PowerPC 64, VMX, VMX128) translated to AArch64, with an
  interpreter behind it.
- **GPU**: the Xenos command stream and shader microcode translated to Vulkan (SPIR-V); works
  with the device's own driver or an installed Turnip build.
- **Sound**: XMA decoding and the console's audio output.
- **System**: a high-level implementation of the console's kernel, threads, files and input.

## Requirements

- An Android device with a 64-bit ARM processor and Vulkan (Android 10 or newer). Development
  and testing are done on Qualcomm Adreno graphics.
- Your own games.

## Legal

Frey does not include or download games, keys or system software, and does not help to obtain
them. Use dumps of games you own.

Frey is an independent project. It is not affiliated with, or endorsed by, Microsoft. Xbox and
Xbox 360 are trademarks of the Microsoft group of companies.

No code from other Xbox 360 emulators is used. File formats, the instruction set and hardware
behaviour come from public documents (listed in `references/README.md`) and from our own
measurements.

## Building

The Android app (`android/`) builds the Rust core (`core/`) itself:

```
cd android
./gradlew :app:assembleDebug
```

It needs the Android SDK and NDK, Rust with the `aarch64-linux-android` target and `cargo-ndk`.
XMA decoding uses FFmpeg's decoder, built separately as a static library by
`tools/build_ffmpeg_xma.sh`.

Command line tools for a computer, used in development:

```
cd core
cargo run --release -p frey-cli --bin frey-inspect -- <dump>            # format, title, files, imports
cargo run --release -p frey-cli --bin frey-disasm -- <dump> --coverage  # instruction use
cargo run --release -p frey-cli --bin frey-run -- <dump>                # run a game
```

## License

Copyright (C) 2026 Aydar Kamaltdinov

Frey is free software, licensed under the GNU General Public License, version 3. The full text
is in [LICENSE](LICENSE).

If you distribute Frey or a work based on it, the license requires you to keep this copyright
notice, to state that you changed the work, and to release your version under the same license
with its source code.

Additional term under section 7(b) of the license: a modified version must keep the original
author's name, "Aydar Kamaltdinov", and a reference to the original Frey project where the
application shows its author (the About screen).

## Third-party software

- [FFmpeg](https://ffmpeg.org) (LGPL 2.1 or later): the XMA decoder, with the patch in
  `tools/patches/`.
- [libadrenotools](https://github.com/bylaws/libadrenotools) (BSD 2-Clause): loading a chosen
  Vulkan driver.
- [idaxex](https://github.com/emoose/idaxex) (BSD 3-Clause): the names of the functions
  exported by the console's system libraries (`xboxkrnl.exe`, `xam.xex`). Only the table of
  names is taken, no code.

</details>

<details>
<summary><b>Подробности (Русский)</b></summary>

## Состояние

Frey находится на ранней стадии. Некоторые игры запускаются и доходят до игрового процесса;
возможны ошибки графики и звука, замедления и вылеты. Разработка пока шла на Need for Speed:
Most Wanted, Beyond Good & Evil HD, Gears of War, Fable II и Forza Horizon 2.

Что уже есть:

- **Игры**: распакованные папки, образы дисков (GDFX), архивы ZArchive (`.zar` с `default.xex` в корне), Games on Demand (SVOD) и пакеты STFS
  (XBLA) читаются напрямую; библиотека показывает названия и обложки.
- **Процессор**: набор инструкций Xenon (PowerPC 64, VMX, VMX128) переводится в AArch64, с
  интерпретатором в запасе.
- **Графика**: поток команд Xenos и микрокод шейдеров переводятся в Vulkan (SPIR-V); работает
  с собственным драйвером устройства или с установленной сборкой Turnip.
- **Звук**: декодирование XMA и звуковой вывод консоли.
- **Система**: высокоуровневая реализация ядра консоли, потоков, файлов и ввода.

## Требования

- Устройство на Android с 64-битным процессором ARM и Vulkan (Android 10 или новее).
  Разработка и проверка идут на графике Qualcomm Adreno.
- Ваши собственные игры.

## Правовая информация

Frey не содержит и не скачивает игры, ключи и системное программное обеспечение и не помогает
их получить. Используйте копии игр, которыми вы владеете.

Frey — независимый проект. Он не связан с Microsoft и не одобрен ею. Xbox и Xbox 360 —
товарные знаки группы компаний Microsoft.

Код других эмуляторов Xbox 360 не используется. Форматы файлов, набор инструкций и поведение
оборудования взяты из открытых документов (список в `references/README.md`) и из собственных
измерений.

## Сборка

Приложение для Android (`android/`) само собирает ядро на Rust (`core/`):

```
cd android
./gradlew :app:assembleDebug
```

Нужны Android SDK и NDK, Rust с целью `aarch64-linux-android` и `cargo-ndk`. Для декодирования
XMA используется декодер FFmpeg; он собирается отдельно как статическая библиотека скриптом
`tools/build_ffmpeg_xma.sh`.

Инструменты командной строки для компьютера, используются в разработке:

```
cd core
cargo run --release -p frey-cli --bin frey-inspect -- <dump>            # формат, название, файлы, импорты
cargo run --release -p frey-cli --bin frey-disasm -- <dump> --coverage  # использование инструкций
cargo run --release -p frey-cli --bin frey-run -- <dump>                # запуск игры
```

## Лицензия

Copyright (C) 2026 Aydar Kamaltdinov

Frey — свободное программное обеспечение под лицензией GNU General Public License версии 3.
Полный текст — в файле [LICENSE](LICENSE).

Если вы распространяете Frey или работу на его основе, лицензия требует сохранить это
уведомление об авторских правах, указать, что вы изменили работу, и выпустить свою версию под
той же лицензией вместе с исходным кодом.

Дополнительное условие по разделу 7(b) лицензии: изменённая версия должна сохранять имя
оригинального автора, «Aydar Kamaltdinov», и указание на оригинальный проект Frey там, где
приложение показывает автора (окно About).

## Стороннее программное обеспечение

- [FFmpeg](https://ffmpeg.org) (LGPL 2.1 или новее): декодер XMA, с патчем из
  `tools/patches/`.
- [libadrenotools](https://github.com/bylaws/libadrenotools) (BSD 2-Clause): загрузка
  выбранного драйвера Vulkan.
- [idaxex](https://github.com/emoose/idaxex) (BSD 3-Clause): имена функций, которые
  экспортируют системные библиотеки консоли (`xboxkrnl.exe`, `xam.xex`). Взята только таблица
  имён, без кода.

</details>

## Author

Aydar Kamaltdinov
