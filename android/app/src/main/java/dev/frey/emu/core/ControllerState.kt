// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.core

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

/** UI-thread state. The core latches taps and samples reports on its own clock. */
class ControllerState(private val currentHandle: () -> Long?) {
    private var buttons = 0
    private val triggers = IntArray(2)
    private val sticks = IntArray(STICK_AXES)
    private var batching = false
    private var dirty = false

    /** One joystick event can change both sticks, the hat and both triggers. */
    fun motion(update: () -> Boolean): Boolean {
        batching = true
        return try {
            update()
        } finally {
            batching = false
            if (dirty) publish()
        }
    }

    fun press(button: Int) = set(button, true)
    fun release(button: Int) = set(button, false)

    fun set(button: Int, pressed: Boolean) {
        val next = if (pressed) buttons or button else buttons and button.inv()
        if (buttons == next) return
        buttons = next
        publish()
    }

    /** [value] in 0..1. */
    fun setTrigger(trigger: Trigger, value: Float) {
        val next = (value.coerceIn(0f, 1f) * TRIGGER_MAX).toInt()
        if (triggers[trigger.ordinal] == next) return
        triggers[trigger.ordinal] = next
        publish()
    }

    /** [x] and [y] in -1..1 with up and right positive. */
    fun setStick(stick: Stick, x: Float, y: Float) {
        val index = stick.ordinal * 2
        val horizontal = toAxis(x)
        val vertical = toAxis(y)
        if (sticks[index] == horizontal && sticks[index + 1] == vertical) return
        sticks[index] = horizontal
        sticks[index + 1] = vertical
        publish()
    }

    /** Focus changes can swallow key-up and the last joystick motion. */
    fun clear() {
        buttons = 0
        triggers.fill(0)
        sticks.fill(0)
        publish()
    }

    fun publish() {
        dirty = batching
        if (batching) return
        NativeCore.setInput(
            currentHandle() ?: return,
            buttons,
            triggers[0],
            triggers[1],
            sticks[0],
            sticks[1],
            sticks[2],
            sticks[3],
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
