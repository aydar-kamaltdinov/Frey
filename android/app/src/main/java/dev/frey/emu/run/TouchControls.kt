// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import dev.frey.emu.core.ControllerState
import dev.frey.emu.core.XboxButton

private val FACE_BUTTON_SIZE = 52.dp
private val SHOULDER_SIZE = 44.dp
/** Opacity of idle and pressed buttons over the frame. */
private const val IDLE_ALPHA = 0.35f
private const val PRESSED_ALPHA = 0.7f

/**
 * On-screen Xbox 360 pad drawn over the frame: triggers, bumpers and d-pad on the left, face
 * buttons on the right, the two analog sticks inside them (`TouchStick`), BACK/START with the
 * stick clicks L3/R3 in between. Controls are translucent so the frame shows through; each is
 * its own touch target, so several can be held at once.
 */
@Composable
fun TouchControls(controller: ControllerState, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TriggerButton("LT", ControllerState.Trigger.LEFT, controller)
                ControlButton("LB", XboxButton.LEFT_SHOULDER, controller, SHOULDER_SIZE, Pill)
            }
            Spacer(Modifier.size(8.dp))
            Diamond(
                top = { ControlButton("▲", XboxButton.DPAD_UP, controller) },
                left = { ControlButton("◀", XboxButton.DPAD_LEFT, controller) },
                right = { ControlButton("▶", XboxButton.DPAD_RIGHT, controller) },
                bottom = { ControlButton("▼", XboxButton.DPAD_DOWN, controller) },
            )
        }
        TouchStick(ControllerState.Stick.LEFT, controller)
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                ControlButton("◁", XboxButton.BACK, controller, SHOULDER_SIZE)
                ControlButton("▷", XboxButton.START, controller, SHOULDER_SIZE)
            }
            // Stick clicks as their own buttons: pressing a stick down has no touch equivalent
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                ControlButton("L3", XboxButton.LEFT_THUMB, controller, SHOULDER_SIZE)
                ControlButton("R3", XboxButton.RIGHT_THUMB, controller, SHOULDER_SIZE)
            }
        }
        TouchStick(ControllerState.Stick.RIGHT, controller)
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ControlButton("RB", XboxButton.RIGHT_SHOULDER, controller, SHOULDER_SIZE, Pill)
                TriggerButton("RT", ControllerState.Trigger.RIGHT, controller)
            }
            Spacer(Modifier.size(8.dp))
            Diamond(
                top = { ControlButton("Y", XboxButton.Y, controller) },
                left = { ControlButton("X", XboxButton.X, controller) },
                right = { ControlButton("B", XboxButton.B, controller) },
                bottom = { ControlButton("A", XboxButton.A, controller) },
            )
        }
    }
}

private val Pill: Shape = RoundedCornerShape(50)

/** Four controls arranged like a d-pad or the face buttons. */
@Composable
private fun Diamond(
    top: @Composable () -> Unit,
    left: @Composable () -> Unit,
    right: @Composable () -> Unit,
    bottom: @Composable () -> Unit,
) {
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        top()
        Row {
            left()
            Spacer(Modifier.size(FACE_BUTTON_SIZE))
            right()
        }
        bottom()
    }
}

/** A button that holds [button] pressed while touched. */
@Composable
private fun ControlButton(
    label: String,
    button: Int,
    controller: ControllerState,
    size: Dp = FACE_BUTTON_SIZE,
    shape: Shape = CircleShape,
) = HoldButton(label, size, shape, onPress = { controller.press(button) }, onRelease = { controller.release(button) })

/** A trigger, fully pulled while touched. */
@Composable
private fun TriggerButton(label: String, trigger: ControllerState.Trigger, controller: ControllerState) =
    HoldButton(
        label,
        SHOULDER_SIZE,
        Pill,
        onPress = { controller.setTrigger(trigger, 1f) },
        onRelease = { controller.setTrigger(trigger, 0f) },
    )

@Composable
private fun HoldButton(label: String, size: Dp, shape: Shape, onPress: () -> Unit, onRelease: () -> Unit) {
    var pressed by remember { mutableStateOf(false) }
    val colors = MaterialTheme.colorScheme
    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier
            .size(size)
            .background(
                if (pressed) colors.primary.copy(alpha = PRESSED_ALPHA) else colors.surfaceVariant.copy(alpha = IDLE_ALPHA),
                shape,
            )
            .pointerInput(label) {
                detectTapGestures(onPress = {
                    pressed = true
                    onPress()
                    tryAwaitRelease()
                    onRelease()
                    pressed = false
                })
            },
    ) {
        Text(label, color = if (pressed) colors.onPrimary else colors.onSurfaceVariant)
    }
}
