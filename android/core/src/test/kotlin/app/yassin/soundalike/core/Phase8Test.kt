package app.yassin.soundalike.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

class Phase8Test {
    private fun answering(status: Int, body: String = "", retryAfter: Int? = null) =
        Http { url, _, _ -> HttpResponse(status, body, url, retryAfter) }

    @Test fun everyPartLengthOfAShortSongStaysInsideIt() {
        for (seconds in 20..31) {
            val limits = Parts.songLimits(seconds)
            for (length in 10..30 step Parts.STEP_SECONDS) {
                val part = Parts.fit(15.0, 15.0 + length, limits)
                assertTrue(part.start >= 0 && part.end <= seconds, "$seconds s song, $length s part: $part")
            }
        }
        assertEquals(30, Parts.songLimits(0).maxSeconds)
    }

    @Test fun namesMadeOfSymbolsAreDifferentNames() {
        assertNotEquals(TextMatch.normalize("!!!"), TextMatch.normalize("???"))
        assertEquals(0, TextMatch.score("÷", "!!!", "+", "???"))
        assertTrue(TextMatch.score("÷", "!!!", "÷", "!!!") > 0)
        assertEquals("beyonce", TextMatch.normalize(" Beyoncé! "))
    }

    @Test fun searchKeepsSongsWhoseTitlesAreSymbols() = runTest {
        val rows = listOf("÷", "×", "×").joinToString(",") { """{"title":"$it","artist":{"name":"Ed Sheeran"}}""" }
        val found = DeezerCatalog(answering(200, """{"data":[$rows]}""")).search("ed sheeran")
        assertEquals(listOf("÷", "×"), found.map { it.title })
    }

    @Test fun aFailedSearchIsNotAnEmptyOne() = runTest {
        val quota = """{"error":{"type":"Exception","message":"Quota limit exceeded","code":4}}"""
        assertFailsWith<SoundalikeError.RateLimited> { DeezerCatalog(answering(200, quota)).search("a") }
        val limited = assertFailsWith<SoundalikeError.RateLimited> { DeezerCatalog(answering(429, "", 7)).search("a") }
        assertEquals(7, limited.retryAfterSeconds)
        assertFailsWith<SoundalikeError.Server> { DeezerCatalog(answering(503, "<html>")).search("a") }
        assertFailsWith<SoundalikeError.Server> { DeezerCatalog(answering(200, """{"error":{"code":800}}""")).search("a") }
        assertEquals(emptyList(), DeezerCatalog(answering(200, """{"data":[],"total":0}""")).search("a"))
    }

    @Test fun aMusicServiceThatIsDownIsNotAnUnknownSong() = runTest {
        val links = listOf(
            "https://open.spotify.com/track/0VjIjW4GlUZAMYd2vXMi3b",
            "https://music.apple.com/us/song/blinding-lights/1499378615",
            "https://music.youtube.com/watch?v=4NRXx6U8ABQ",
        ).map { checkNotNull(SharedLink.find(it)) }
        for (link in links) {
            val limited = assertFailsWith<SoundalikeError.RateLimited> { SeedResolver(answering(429, "", 9)).resolve(link) }
            assertEquals(9, limited.retryAfterSeconds)
            val down = assertFailsWith<SoundalikeError.Server> { SeedResolver(answering(503)).resolve(link) }
            assertEquals(503, down.status)
            assertFailsWith<SoundalikeError.SongNotIdentified> { SeedResolver(answering(404)).resolve(link) }
        }
    }
}
