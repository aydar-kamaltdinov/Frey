// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import dev.frey.emu.core.ControllerState
import dev.frey.emu.core.XboxButton
import kotlin.math.abs

/**
 * Physical controllers (the Odin's built-in one, Bluetooth pads) mapped onto the Xbox 360 pad
 * by label: Android's BUTTON_A is A (the bottom button), as on an Xbox pad (Frey decision of
 * 2026-10-26).
 */
object GamepadInput {
    /** The hat counts as pressed beyond this. */
    private const val DIGITAL_THRESHOLD = 0.5f

    private val KEY_BUTTONS = mapOf(
        KeyEvent.KEYCODE_BUTTON_A to XboxButton.A,
        KeyEvent.KEYCODE_BUTTON_B to XboxButton.B,
        KeyEvent.KEYCODE_BUTTON_X to XboxButton.X,
        KeyEvent.KEYCODE_BUTTON_Y to XboxButton.Y,
        KeyEvent.KEYCODE_BUTTON_L1 to XboxButton.LEFT_SHOULDER,
        KeyEvent.KEYCODE_BUTTON_R1 to XboxButton.RIGHT_SHOULDER,
        KeyEvent.KEYCODE_BUTTON_START to XboxButton.START,
        KeyEvent.KEYCODE_BUTTON_SELECT to XboxButton.BACK,
        KeyEvent.KEYCODE_BUTTON_THUMBL to XboxButton.LEFT_THUMB,
        KeyEvent.KEYCODE_BUTTON_THUMBR to XboxButton.RIGHT_THUMB,
        KeyEvent.KEYCODE_DPAD_UP to XboxButton.DPAD_UP,
        KeyEvent.KEYCODE_DPAD_DOWN to XboxButton.DPAD_DOWN,
        KeyEvent.KEYCODE_DPAD_LEFT to XboxButton.DPAD_LEFT,
        KeyEvent.KEYCODE_DPAD_RIGHT to XboxButton.DPAD_RIGHT,
    )

    /** Digital trigger keys (pads without analog triggers report L2/R2 as keys). */
    private val KEY_TRIGGERS = mapOf(
        KeyEvent.KEYCODE_BUTTON_L2 to ControllerState.Trigger.LEFT,
        KeyEvent.KEYCODE_BUTTON_R2 to ControllerState.Trigger.RIGHT,
    )

    /** Applies a key; false for keys that are not controller controls. */
    fun applyKey(keyCode: Int, pressed: Boolean, state: ControllerState): Boolean {
        KEY_BUTTONS[keyCode]?.let {
            state.set(it, pressed)
            return true
        }
        KEY_TRIGGERS[keyCode]?.let {
            state.setTrigger(it, if (pressed) 1f else 0f)
            return true
        }
        return false
    }

    /** True when a gamepad is connected; on-screen controls are then hidden by default. */
    fun hasGamepad(): Boolean = InputDevice.getDeviceIds().any { id ->
        val sources = InputDevice.getDevice(id)?.sources ?: 0
        sources and InputDevice.SOURCE_GAMEPAD == InputDevice.SOURCE_GAMEPAD
    }

    /**
     * Applies a joystick move: both sticks (Android's y grows downwards, XInput's upwards), the
     * hat as the d-pad and the analog triggers. Returns false for other events.
     */
    fun applyMotion(event: MotionEvent, state: ControllerState): Boolean {
        if (event.source and InputDevice.SOURCE_JOYSTICK != InputDevice.SOURCE_JOYSTICK ||
            event.action != MotionEvent.ACTION_MOVE
        ) {
            return false
        }
        fun axis(axis: Int): Float {
            val value = event.getAxisValue(axis)
            val flat = event.device?.getMotionRange(axis, event.source)?.flat ?: 0f
            return if (abs(value) > flat) value else 0f
        }
        state.setStick(ControllerState.Stick.LEFT, axis(MotionEvent.AXIS_X), -axis(MotionEvent.AXIS_Y))
        // Pads report the right stick on Z/RZ or on RX/RY (the Odin's layout has both); take
        // the pair that is deflected more
        val (zx, zy) = axis(MotionEvent.AXIS_Z) to axis(MotionEvent.AXIS_RZ)
        val (rx, ry) = axis(MotionEvent.AXIS_RX) to axis(MotionEvent.AXIS_RY)
        val (rightX, rightY) = if (abs(rx) + abs(ry) > abs(zx) + abs(zy)) rx to ry else zx to zy
        state.setStick(ControllerState.Stick.RIGHT, rightX, -rightY)

        val hatX = axis(MotionEvent.AXIS_HAT_X)
        val hatY = axis(MotionEvent.AXIS_HAT_Y)
        state.set(XboxButton.DPAD_LEFT, hatX < -DIGITAL_THRESHOLD)
        state.set(XboxButton.DPAD_RIGHT, hatX > DIGITAL_THRESHOLD)
        state.set(XboxButton.DPAD_UP, hatY < -DIGITAL_THRESHOLD)
        state.set(XboxButton.DPAD_DOWN, hatY > DIGITAL_THRESHOLD)

        // Controllers report triggers as LTRIGGER/RTRIGGER or as BRAKE/GAS
        state.setTrigger(
            ControllerState.Trigger.LEFT,
            maxOf(axis(MotionEvent.AXIS_LTRIGGER), axis(MotionEvent.AXIS_BRAKE)),
        )
        state.setTrigger(
            ControllerState.Trigger.RIGHT,
            maxOf(axis(MotionEvent.AXIS_RTRIGGER), axis(MotionEvent.AXIS_GAS)),
        )
        return true
    }
}
