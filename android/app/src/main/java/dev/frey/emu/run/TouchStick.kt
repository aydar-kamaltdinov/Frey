// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import dev.frey.emu.core.ControllerState
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Diameter of a stick's base, and of the knob that follows the finger. */
private val STICK_SIZE = 120.dp
private val KNOB_SIZE = 52.dp
/** Opacity of the base and of the knob, idle and held. */
private const val BASE_ALPHA = 0.25f
private const val KNOB_IDLE_ALPHA = 0.35f
private const val KNOB_HELD_ALPHA = 0.7f

/**
 * An on-screen analog stick. A touch anywhere on the base deflects it at once (no drag
 * threshold) towards the finger, full deflection at the base's edge and held there beyond it;
 * lifting the finger centres it. It follows only the finger that touched it, so another finger
 * can hold buttons or the other stick meanwhile. Android's y grows downwards, the pad's
 * upwards: y is flipped here, as for physical sticks (`GamepadInput`).
 */
@Composable
fun TouchStick(stick: ControllerState.Stick, controller: ControllerState, modifier: Modifier = Modifier) {
    // The knob's offset from the centre, -1..1 on each axis (screen orientation)
    var deflection by remember { mutableStateOf(Offset.Zero) }
    var held by remember { mutableStateOf(false) }
    val colors = MaterialTheme.colorScheme
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .size(STICK_SIZE)
            .background(colors.surfaceVariant.copy(alpha = BASE_ALPHA), CircleShape)
            .pointerInput(stick) {
                val radius = size.width / 2f
                val centre = Offset(radius, radius)
                fun follow(position: Offset) {
                    deflection = clampToCircle((position - centre) / radius)
                    controller.setStick(stick, deflection.x, -deflection.y)
                }
                awaitEachGesture {
                    val down = awaitFirstDown()
                    held = true
                    down.consume()
                    follow(down.position)
                    while (true) {
                        val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                        if (!change.pressed) break
                        change.consume()
                        follow(change.position)
                    }
                    held = false
                    deflection = Offset.Zero
                    controller.setStick(stick, 0f, 0f)
                }
            },
    ) {
        val travel = (STICK_SIZE - KNOB_SIZE) / 2
        Box(
            modifier = Modifier
                .offset {
                    val pixels = travel.toPx()
                    IntOffset((deflection.x * pixels).roundToInt(), (deflection.y * pixels).roundToInt())
                }
                .size(KNOB_SIZE)
                .background(
                    if (held) colors.primary.copy(alpha = KNOB_HELD_ALPHA) else colors.surfaceVariant.copy(alpha = KNOB_IDLE_ALPHA),
                    CircleShape,
                ),
        )
    }
}

/** [offset] scaled back onto the unit circle when it lies outside it. */
private fun clampToCircle(offset: Offset): Offset {
    val length = sqrt(offset.x * offset.x + offset.y * offset.y)
    return if (length > 1f) offset / length else offset
}
