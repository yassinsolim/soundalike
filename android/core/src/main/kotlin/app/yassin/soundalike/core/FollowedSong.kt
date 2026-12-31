package app.yassin.soundalike.core

/**
 * The playing song a list of soundalikes belongs to, so the screen can offer to follow the player
 * once it has moved on to another song.
 */
class FollowedSong {
    /** A song as the player reports it. `key` is its Spotify URI when known, else its app, title and artist. */
    data class Playing(val key: String, val title: String, val artist: String)

    private var asked: Playing? = null
    private var answered = false
    private var followed: Playing? = null

    /** A new request. `playing` is the song asked about when the request was "what is playing now". */
    fun ask(playing: Playing? = null) {
        asked = playing
        answered = false
        followed = null
    }

    /**
     * The first answer to the request arrived, for the song `title`; `now` is what plays at that moment.
     * The answer can take seconds or come only after a retry, so the player may have moved on since
     * [ask]: the list still belongs to the song asked about. Later answers (a part of it) change nothing.
     */
    fun answer(now: Playing?, title: String) {
        if (answered) return
        answered = true
        followed = asked ?: now?.takeIf { TextMatch.normalize(it.title) == TextMatch.normalize(title) }
    }

    /** The user started this song from the list: it is not a song the player moved on to by itself. */
    fun choose(song: Playing) {
        followed = song
    }

    /** True once the player is on another song than the one the list belongs to. */
    fun movedOnTo(now: Playing): Boolean {
        val known = followed ?: return false
        return known.key != now.key && !sameSong(known, now)
    }

    /**
     * The key alone would call one song two: the player may name its URI only later, and Spotify
     * may play another release of a chosen song, under another id.
     */
    private fun sameSong(one: Playing, other: Playing): Boolean =
        TextMatch.coreTitle(one.title) == TextMatch.coreTitle(other.title) &&
            TextMatch.primaryArtist(one.artist) == TextMatch.primaryArtist(other.artist)
}
