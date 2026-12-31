package app.yassin.soundalike.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** What the results sheet and the floating button decide from what the player and the screen report. */
class ScreenStateTest {
    private val asked = FollowedSong.Playing("spotify:track:A", "Hello", "Adele")
    private val next = FollowedSong.Playing("spotify:track:B", "Halo", "Beyoncé")

    @Test fun aSongSkippedWhileTheListLoadsIsOffered() {
        val followed = FollowedSong()
        followed.ask(asked)
        followed.answer(now = next, title = "Hello") // the player moved on before the answer came
        assertTrue(followed.movedOnTo(next))
        assertFalse(followed.movedOnTo(asked))
    }

    @Test fun aLinkToThePlayingSongFollowsThePlayer() {
        val followed = FollowedSong()
        followed.ask()
        assertFalse(followed.movedOnTo(next)) // nothing is listed yet
        followed.answer(now = asked, title = "HELLO!")
        assertFalse(followed.movedOnTo(asked))
        assertTrue(followed.movedOnTo(next))
        // Matching a part later is still about the same song, whatever plays by then.
        followed.answer(now = next, title = "Hello")
        assertTrue(followed.movedOnTo(next))
    }

    @Test fun aLinkToAnotherSongThanThePlayingOneFollowsNothing() {
        val followed = FollowedSong()
        followed.ask()
        followed.answer(now = next, title = "Hello")
        assertFalse(followed.movedOnTo(next))
        assertFalse(followed.movedOnTo(asked))
    }

    @Test fun theSameSongUnderAnotherKeyIsNotANewSong() {
        val followed = FollowedSong()
        followed.ask(FollowedSong.Playing("com.spotify.music|Hello|Adele", "Hello", "Adele"))
        followed.answer(now = null, title = "Hello")
        assertFalse(followed.movedOnTo(asked)) // Spotify named its track only later
        followed.choose(FollowedSong.Playing("spotify:track:C", "Halo", "Beyoncé"))
        assertFalse(followed.movedOnTo(FollowedSong.Playing("spotify:track:D", "Halo - Remastered", "Beyoncé, Jay-Z")))
        // Another song that only shares the title is a new one.
        assertTrue(followed.movedOnTo(FollowedSong.Playing("spotify:track:E", "Halo", "Depeche Mode")))
    }

    @Test fun theButtonStaysOnTheScreenWhenThePhoneIsTurned() {
        // Dragged near the bottom left of a 1080 x 2400 portrait screen: kept there …
        assertEquals(900 to 1000, ButtonPlace.onScreen(900, 1000, 120, 1080, 2400))
        // … and moved up to the bottom edge of the landscape one.
        assertEquals(900 to 480, ButtonPlace.onScreen(900, 1000, 120, 2400, 1080))
        assertEquals(960 to -1140, ButtonPlace.onScreen(5000, -5000, 120, 1080, 2400))
        assertEquals(0 to 0, ButtonPlace.onScreen(-50, 0, 120, 1080, 2400))
        assertEquals(0 to 0, ButtonPlace.onScreen(10, 10, 120, 100, 100)) // a screen smaller than the button
    }
}
