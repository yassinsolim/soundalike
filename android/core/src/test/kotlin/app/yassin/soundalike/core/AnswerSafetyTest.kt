package app.yassin.soundalike.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.yield

class AnswerSafetyTest {
    private val seed = Seed("Hello", "Adele", source = MusicSource.SEARCH)

    /** The results list is keyed by [Match.id]; Compose throws on a key it has seen, which closes the app. */
    @Test fun aSongAnsweredTwiceIsListedOnce() {
        val row = """{"title":"Halo","artist":"Beyoncé","match":80,"deezer_id":7}"""
        val other = """{"title":"Halo","artist":"Beyoncé","match":70}"""
        val mobile = """{"ok":true,"query":{"title":"Hello","artist":"Adele"},"results":[$row,$other,$row,$other]}"""
        assertEquals(listOf(80, 70), SoundalikeClient.parseMobile(mobile, MusicSource.SEARCH, null).matches.map { it.match })

        val first = """{"id":7,"title":"Halo","artist":"Beyoncé","match":80}"""
        val again = """{"id":7,"title":"Halo","artist":"Beyoncé","match":60}"""
        val anysong = """{"ok":true,"query":{"id":1},"results":{"main":[$first,$again]}}"""
        assertEquals(listOf(80), SoundalikeClient.parseAnysong(anysong, seed).matches.map { it.match })
    }

    /** Closing the part picker while it loads must not mark the song as one the service can't cut. */
    @Test fun closingThePickerIsNotAnAnswerAboutTheSong() = runTest {
        var answered = false
        val waiting = launch {
            SoundalikeClient({ _, _, _ -> awaitCancellation() }).songLength(1)
            answered = true
        }
        yield()
        waiting.cancelAndJoin()
        assertFalse(answered)
        assertNull(SoundalikeClient({ _, _, _ -> throw SoundalikeError.Offline() }).songLength(1))
    }
}
