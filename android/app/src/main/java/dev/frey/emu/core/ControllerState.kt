// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.core

import java.util.concurrent.atomic.AtomicInteger

/**
 * XINPUT_GAMEPAD button bits (Microsoft XInput); the same values as `button` in
 * core/crates/system/src/kernel/input.rs.
 */
object XboxButton {
    const val DPAD_UP = 0x0001
    const val DPAD_DOWN = 0x0002
    const val DPAD_LEFT = 0x0004
    const val DPAD_RIGHT = 0x0008
    const val START = 0x0010
    const val BACK = 0x0020
    const val LEFT_THUMB = 0x0040
    const val RIGHT_THUMB = 0x0080
    const val LEFT_SHOULDER = 0x0100
    const val RIGHT_SHOULDER = 0x0200
    const val A = 0x1000
    const val B = 0x2000
    const val X = 0x4000
    const val Y = 0x8000
}

/**
 * The controller as the user holds it right now. Written from the UI thread (keys,
 * touches, joystick motion), passed to the core by the frame loop once per display frame,
 * hence atomics. A quick tap can begin and end between two passes, so every press is also
 * latched until the next pass has carried it to the core.
 */
class ControllerState {
    private val buttons = AtomicInteger(0)
    /** Buttons pressed since the last [applyTo], kept even if released meanwhile. */
    private val latched = AtomicInteger(0)
    private val triggers = Array(2) { AtomicInteger(0) }
    private val sticks = Array(STICK_AXES) { AtomicInteger(0) }

    fun press(button: Int) {
        buttons.getAndUpdate { it or button }
        latched.getAndUpdate { it or button }
    }

    fun release(button: Int) {
        buttons.getAndUpdate { it and button.inv() }
    }

    fun set(button: Int, pressed: Boolean) = if (pressed) press(button) else release(button)

    /** [value] in 0..1. */
    fun setTrigger(trigger: Trigger, value: Float) {
        triggers[trigger.ordinal].set((value.coerceIn(0f, 1f) * TRIGGER_MAX).toInt())
    }

    /** [x] and [y] in -1..1 with up and right positive. */
    fun setStick(stick: Stick, x: Float, y: Float) {
        sticks[stick.ordinal * 2].set(toAxis(x))
        sticks[stick.ordinal * 2 + 1].set(toAxis(y))
    }

    /** Hands the current state to the core. */
    fun applyTo(handle: Long) {
        NativeCore.setInput(
            handle,
            buttons.get() or latched.getAndSet(0),
            triggers[0].get(),
            triggers[1].get(),
            sticks[0].get(),
            sticks[1].get(),
            sticks[2].get(),
            sticks[3].get(),
        )
    }

    enum class Stick { LEFT, RIGHT }
    enum class Trigger { LEFT, RIGHT }

    private companion object {
        const val STICK_AXES = 4
        /** Full deflection on the XInput stick scale. */
        const val STICK_MAX = 32767
        const val TRIGGER_MAX = 255

        fun toAxis(value: Float): Int = (value.coerceIn(-1f, 1f) * STICK_MAX).toInt()
    }
}
