package app.yassin.soundalike.core

/**
 * Keeps the floating button on the screen. Its place is kept in pixels from the right edge and from
 * the middle of the height, so a place near the bottom in portrait lies below the screen in landscape.
 */
object ButtonPlace {
    /** `x` counts from the right edge leftwards, `y` from the middle downwards; the button is `size` wide and high. */
    fun onScreen(x: Int, y: Int, size: Int, screenWidth: Int, screenHeight: Int): Pair<Int, Int> {
        val left = maxOf(0, screenWidth - size)
        val down = maxOf(0, (screenHeight - size) / 2)
        return x.coerceIn(0, left) to y.coerceIn(-down, down)
    }
}
