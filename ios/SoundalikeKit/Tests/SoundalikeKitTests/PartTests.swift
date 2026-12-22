import Foundation
import Testing
@testable import SoundalikeKit
@testable import SoundalikeUI

private func fixture(_ name: String) throws -> Data {
    try Data(contentsOf: #require(Bundle.module.url(forResource: name, withExtension: nil, subdirectory: "Fixtures")))
}

@Suite struct PartParsingTests {
    @Test func partsPartAndExcerpt() throws {
        let results = try SoundalikeClient.parseMobile(try fixture("mobile-parts.json"), source: .spotify, sharedURL: nil)
        #expect(results.seed.deezerID == 908604612)
        let parts = try #require(results.parts)
        #expect(parts.minSeconds == 10 && parts.maxSeconds == 30 && parts.previewSeconds == 30)
        #expect(parts.songOffset == 48)
        #expect(parts.excerpt == ExcerptLimits(minSeconds: 10, maxSeconds: 30, maxBytes: 6_291_456))
        #expect(results.part == PartSpan(start: 10, end: 20.5))
    }

    @Test func wholePreviewHasNoPartNorExcerpt() throws {
        let results = try SoundalikeClient.parseMobile(try fixture("mobile-whole.json"), source: .spotify, sharedURL: nil)
        let parts = try #require(results.parts)
        #expect(parts.songOffset == nil)
        #expect(parts.excerpt == nil)
        #expect(results.part == nil)
    }

    @Test func serverWithoutPartsHasNoControl() throws {
        let body = #"{"ok":true,"query":{"title":"a","artist":"b"},"results":[{"title":"c","artist":"d","match":50}]}"#
        let results = try SoundalikeClient.parseMobile(Data(body.utf8), source: .spotify, sharedURL: nil)
        #expect(results.parts == nil)
        #expect(results.part == nil)
    }

    @Test func previewURLs() throws {
        let results = try SoundalikeClient.parseMobile(try fixture("mobile-parts.json"), source: .spotify, sharedURL: nil)
        #expect(results.matches[0].previewURL?.host == "cdnt-preview.dzcdn.net")
        #expect(results.matches[1].previewURL == nil)
        let fresh = Data(#"{"ok": true, "preview": "https://cdnt-preview.dzcdn.net/api/1/x.mp3?hdnea=1", "cover": ""}"#.utf8)
        #expect(SoundalikeClient.parsePreview(fresh)?.absoluteString == "https://cdnt-preview.dzcdn.net/api/1/x.mp3?hdnea=1")
        #expect(SoundalikeClient.parsePreview(Data(#"{"ok": false, "error": "no preview"}"#.utf8)) == nil)
    }

    @Test func excerptAnswer() throws {
        let seed = Seed(title: "Blinding Lights", artist: "The Weeknd", source: .spotify, deezerID: 908604612)
        let results = try SoundalikeClient.parseAnysong(try fixture("excerpt.json"), seed: seed)
        #expect(results.matches.map(\.title) == ["STAY", "Blinding Lights"])
        #expect(results.parts?.excerpt?.maxBytes == 6_291_456)
        #expect(results.seed.deezerID == 908604612)
    }

    @Test func partQueryHasAtMostOneDecimal() {
        #expect(PartSpan(start: 10, end: 20).query == "10-20")
        #expect(PartSpan(start: 2.5, end: 12.54).query == "2.5-12.5")
        #expect(PartSpan(start: 0.04, end: 29.99).query == "0-30")
    }
}

@Suite struct PartLabelTests {
    @Test func previewTimesAreSongTimesOnlyWhenTheServerSaysWhereThePreviewIs() {
        let span = PartSpan(start: 10, end: 25)
        #expect(PartTimeline.preview(PartLimits(songOffset: 48)).describe(span) == "0:58–1:13 of the song")
        #expect(PartTimeline.preview(PartLimits(songOffset: nil)).describe(span) == "0:10–0:25 of the preview")
    }

    @Test func chips() {
        let seed = Seed(title: "a", artist: "b", source: .spotify)
        var results = SoundalikeResults(seed: seed, matches: [], route: "mobile", parts: PartLimits(songOffset: 48), part: PartSpan(start: 10, end: 25))
        #expect(PartRow.chip(for: results) == "Matching 0:58–1:13 of the song")
        results.parts = PartLimits(songOffset: nil)
        #expect(PartRow.chip(for: results) == "Matching 0:10–0:25 of the preview")
        results.part = nil
        #expect(PartRow.chip(for: results) == nil)
        results.songPart = PartSpan(start: 100, end: 125)
        #expect(PartRow.chip(for: results) == "Matching 1:40–2:05 of the song")
        results.unverified = true
        #expect(PartRow.chip(for: results) == "Matching 1:40–2:05 of the song · unverified recording")
        results.songPart = nil
        results.clip = ClipInfo(source: .file, start: 62, end: 77)
        #expect(PartRow.chip(for: results) == "Matching your clip (1:02–1:17 of your file)")
        results.clip = ClipInfo(source: .recording, start: 0, end: 15)
        #expect(PartRow.chip(for: results) == "Matching your clip (0:00–0:15 of your recording)")
    }

    @Test func clipSourcesOnlyWithExcerpt() {
        #expect(PartRow.clipLengths(PartLimits(), allowsClips: true).isEmpty)
        let excerpt = PartLimits(excerpt: ExcerptLimits(minSeconds: 10, maxSeconds: 30, maxBytes: 6_291_456))
        #expect(PartRow.clipLengths(excerpt, allowsClips: true) == [10, 15, 20])
        #expect(PartRow.clipLengths(excerpt, allowsClips: false).isEmpty)
        // Clamped to the server's limits and size.
        #expect(AudioClip.lengths(for: ExcerptLimits(minSeconds: 12, maxSeconds: 30, maxBytes: 6_291_456)) == [15, 20])
        #expect(AudioClip.lengths(for: ExcerptLimits(minSeconds: 10, maxSeconds: 30, maxBytes: 700_000)) == [10, 15])
    }

    @Test func thePreviewTakesTenToTwentySeconds() {
        let preview = PartTimeline.preview(PartLimits())
        #expect(preview.lengths == [10, 15, 20])
        #expect(preview.initial(nil) == PartSpan(start: 10, end: 20))
        #expect(PartTimeline.preview(PartLimits(minSeconds: 15)).lengths == [15, 20])
        // A server whose shortest part is over 20 s still gets parts it takes.
        #expect(PartTimeline.preview(PartLimits(minSeconds: 25)).initial(nil) == PartSpan(start: 5, end: 30))
    }

    @Test func theWholeSongTakesTenToThirtySecondsOfAllOfIt() {
        let song = PartTimeline.song(SongPartLimits(duration: 213))
        #expect(song.lengths == [10, 15, 20, 25, 30])
        #expect(song.total == 213)
        // 15 s a third of the way in, on the 5-second grid.
        #expect(song.initial(nil) == PartSpan(start: 65, end: 80))
        #expect(song.describe(PartSpan(start: 100, end: 125)) == "1:40–2:05 of the song")
        // The part on screen opens as it is, also off the grid.
        #expect(song.initial(PartSpan(start: 102, end: 127)) == PartSpan(start: 102, end: 127))
        #expect(PartTimeline.song(SongPartLimits(duration: 213, maxSeconds: 20)).lengths == [10, 15, 20])
    }

    @Test func aShortSongTakesPartsUpToItsWholeLength() throws {
        // 24 s: the part service takes up to 24 s, though the longest button is 20 s.
        let limits = try #require(SoundalikeClient.parseSongPartLimits(Data(#"{"ok": true, "duration": 24, "min_s": 10, "max_s": 30}"#.utf8)))
        let song = PartTimeline.song(limits)
        #expect(song.lengths == [10, 15, 20])
        #expect(song.typed("0-24", keeping: PartSpan(start: 5, end: 20)) == PartSpan(start: 0, end: 24))
        #expect(song.fit(PartSpan(start: 0, end: 30)) == PartSpan(start: 0, end: 24))
        #expect(song.typingHint == "Type 10 to 24 seconds between 0:00 and 0:24, like 0:05–0:20.")
    }

    @Test func anExactPartCanBeTyped() {
        let song = PartTimeline.song(SongPartLimits(duration: 213))
        let current = PartSpan(start: 65, end: 80)
        #expect(song.typed("1:40–2:05", keeping: current) == PartSpan(start: 100, end: 125))
        #expect(song.typed("100-125", keeping: current) == PartSpan(start: 100, end: 125))
        #expect(song.typed(" 1:40 to 2:05 ", keeping: current) == PartSpan(start: 100, end: 125))
        #expect(song.typed("2:00", keeping: current) == PartSpan(start: 120, end: 135))
        // Longer than 30 s, past the end, backwards, or not a time.
        #expect(song.typed("100-140", keeping: current) == nil)
        #expect(song.typed("3:30-3:50", keeping: current) == nil)
        #expect(song.typed("2:05-1:40", keeping: current) == nil)
        #expect(song.typed("soon", keeping: current) == nil)
        #expect(song.typed("", keeping: current) == nil)
        // The preview takes the times it shows: song times when the server says where it starts.
        let preview = PartTimeline.preview(PartLimits(songOffset: 48))
        #expect(preview.typed("0:58–1:13", keeping: current) == PartSpan(start: 10, end: 25))
        #expect(preview.typed("1:40-2:05", keeping: current) == nil)
    }
}

@Suite struct WAVTests {
    private func u32(_ data: Data, _ at: Int) -> UInt32 { data.subdata(in: at..<at + 4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }.littleEndian }
    private func u16(_ data: Data, _ at: Int) -> UInt16 { data.subdata(in: at..<at + 2).withUnsafeBytes { $0.loadUnaligned(as: UInt16.self) }.littleEndian }

    @Test func header() {
        let wav = WAV.encode([0, 1, -1, 0.5], sampleRate: 22_050)
        #expect(wav.count == 44 + 8)
        #expect(String(decoding: wav[0..<4], as: UTF8.self) == "RIFF")
        #expect(u32(wav, 4) == UInt32(wav.count - 8))
        #expect(String(decoding: wav[8..<16], as: UTF8.self) == "WAVEfmt ")
        #expect(u32(wav, 16) == 16)
        #expect(u16(wav, 20) == 1) // PCM
        #expect(u16(wav, 22) == 1) // mono
        #expect(u32(wav, 24) == 22_050)
        #expect(u32(wav, 28) == 44_100) // bytes per second
        #expect(u16(wav, 32) == 2)
        #expect(u16(wav, 34) == 16)
        #expect(String(decoding: wav[36..<40], as: UTF8.self) == "data")
        #expect(u32(wav, 40) == 8)
        #expect(Int16(bitPattern: u16(wav, 46)) == 32767)
        #expect(Int16(bitPattern: u16(wav, 48)) == -32767)
    }

    @Test func sizeOfAClip() {
        // 20 s at 22,050 Hz, 16-bit mono: 882,000 bytes of samples, well under the server's 6 MB.
        #expect(WAV.size(frames: 20 * AudioClip.sampleRate) == 882_044)
        #expect(WAV.encode([Float](repeating: 0.1, count: 15 * AudioClip.sampleRate)).count == WAV.size(frames: 15 * AudioClip.sampleRate))
    }

    @Test func resampleAndSilence() throws {
        let tone = (0..<48_000).map { Float(sin(Double($0) * 2 * .pi * 440 / 48_000)) * 0.2 }
        let clip = try AudioClip.resample(tone, from: 48_000)
        #expect(abs(clip.count - 22_050) < 64)
        #expect(!AudioClip.isSilent(clip))
        #expect(AudioClip.isSilent([Float](repeating: 0.0005, count: 1000)))
        #expect(abs((AudioClip.normalized(tone).map(abs).max() ?? 0) - 0.98) < 0.001)
    }

    @Test func aClipIsExactlyItsLength() {
        let ten = 10 * AudioClip.sampleRate
        #expect(AudioClip.exactly([Float](repeating: 0.1, count: ten + 900), seconds: 10)?.count == ten)
        // Resampling lost a few frames: filled with silence, so the server doesn't refuse it as shorter than 10 s.
        let filled = AudioClip.exactly([Float](repeating: 0.1, count: ten - 50), seconds: 10)
        #expect(filled?.count == ten)
        #expect(filled?.last == 0)
        #expect(AudioClip.exactly([Float](repeating: 0.1, count: ten - 3_000), seconds: 10) == nil)
    }
}

@Suite struct ExcerptErrorTests {
    private func error(_ status: Int, _ body: String = "{}", retryAfter: String? = nil) -> SoundalikeError? {
        SoundalikeClient.excerptError(status: status, retryAfter: retryAfter, body: Data(body.utf8))
    }

    @Test func mapping() {
        #expect(error(200) == nil)
        #expect(error(429, retryAfter: "10") == .rateLimited(retryAfter: 10))
        #expect(error(503, retryAfter: "2") == .busy(retryAfter: 2))
        #expect(error(503) == .busy(retryAfter: nil))
        #expect(error(404, #"{"ok":false,"error":"unknown track"}"#) == .clip("Soundalike couldn't find this song to match your clip against."))
        #expect(error(404, #"{"ok":false,"error":"not found"}"#) == .clip("Matching your own clip isn't available right now."))
        #expect(error(413)?.errorDescription?.contains("too large") == true)
        #expect(error(415)?.errorDescription?.contains("can't read") == true)
        #expect(error(422, #"{"ok":false,"error":"the clip is silent"}"#)?.errorDescription?.contains("silent") == true)
        #expect(error(422, #"{"ok":false,"error":"clip must be 10 to 30 s"}"#)?.errorDescription?.contains("10 to 30 seconds") == true)
        #expect(error(408)?.errorDescription?.contains("too long to upload") == true)
        #expect(error(502) == .server(502))
        #expect(SoundalikeError.rateLimited(retryAfter: 10).errorDescription == "Too many requests. Try again in 10 seconds.")
        #expect(SoundalikeError.busy(retryAfter: 2).errorDescription == "Soundalike is matching another clip. Try again in 2 seconds.")
    }
}

/// Answers requests from a closure, so the client's fallbacks run without a network. `delay` holds an answer back
/// on the loading thread's run loop; a request cancelled meanwhile is never answered.
final class StubProtocol: URLProtocol {
    nonisolated(unsafe) static var handler: ((URLRequest) -> (Int, [String: String], Data))?
    nonisolated(unsafe) static var delay: ((URLRequest) -> TimeInterval)?
    nonisolated(unsafe) private static var log: [URLRequest] = []
    private static let lock = NSLock()
    private var timer: Timer?

    static var requests: [URLRequest] { lock.withLock { log } }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.lock.withLock { Self.log.append(request) }
        let wait = Self.delay?(request) ?? 0
        guard wait > 0 else { return answer() }
        let timer = Timer(timeInterval: wait, repeats: false) { [weak self] _ in self?.answer() }
        RunLoop.current.add(timer, forMode: .common)
        self.timer = timer
    }

    override func stopLoading() {
        timer?.invalidate()
        timer = nil
    }

    private func answer() {
        let (status, headers, body) = Self.handler?(request) ?? (500, [:], Data())
        let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    static func client() -> SoundalikeClient {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubProtocol.self]
        lock.withLock { log = [] }
        handler = nil
        delay = nil
        return SoundalikeClient(http: HTTP(session: URLSession(configuration: configuration)))
    }
}

@Suite(.serialized, .timeLimit(.minutes(1))) struct PartRequestTests {
    let seed = Seed(title: "Blinding Lights", artist: "The Weeknd", source: .spotify, deezerID: 908604612)

    private func part(_ request: URLRequest) -> String? {
        URLComponents(url: request.url!, resolvingAgainstBaseURL: false)?.queryItems?.first { $0.name == "part" }?.value
    }

    private func query(_ request: URLRequest) -> [String: String] {
        let items = URLComponents(url: request.url!, resolvingAgainstBaseURL: false)?.queryItems ?? []
        return Dictionary(items.map { ($0.name, $0.value ?? "") }, uniquingKeysWith: { first, _ in first })
    }

    private var partRequests: [URLRequest] { StubProtocol.requests.filter { $0.url?.path == "/api/anysong/part" } }

    @Test func partIsSentAndEchoed() async throws {
        let client = StubProtocol.client()
        let body = try fixture("mobile-parts.json")
        StubProtocol.handler = { _ in (200, [:], body) }
        let results = try await client.similar(to: seed, part: PartSpan(start: 10, end: 20.5))
        #expect(part(StubProtocol.requests[0]) == "10-20.5")
        #expect(results.part == PartSpan(start: 10, end: 20.5))
    }

    @Test func partNotEchoedIsDropped() async throws {
        let client = StubProtocol.client()
        let body = try fixture("mobile-whole.json")
        StubProtocol.handler = { _ in (200, [:], body) }
        let results = try await client.similar(to: seed, part: PartSpan(start: 10, end: 20))
        #expect(StubProtocol.requests.count == 1)
        #expect(results.part == nil)
        #expect(PartRow.chip(for: results) == nil)
    }

    @Test func refusedPartIsAskedOnceWithout() async throws {
        let client = StubProtocol.client()
        let body = try fixture("mobile-whole.json")
        StubProtocol.handler = { request in
            URLComponents(url: request.url!, resolvingAgainstBaseURL: false)?.queryItems?.contains { $0.name == "part" } == true
                ? (404, [:], Data(#"{"ok":false,"error":{"code":"invalid_parameter","message":"no"}}"#.utf8))
                : (200, [:], body)
        }
        let results = try await client.similar(to: seed, part: PartSpan(start: 10, end: 20))
        #expect(StubProtocol.requests.count == 2)
        #expect(part(StubProtocol.requests[0]) == "10-20")
        #expect(part(StubProtocol.requests[1]) == nil)
        #expect(results.part == nil)
        #expect(results.matches.count == 1)
    }

    @Test func clipIsPostedWithTheSongAndLength() async throws {
        let client = StubProtocol.client()
        let body = try fixture("excerpt.json")
        StubProtocol.handler = { request in
            request.url?.host == "api.deezer.com" ? (200, [:], Data(#"{"isrc":"X","album":{"cover_big":"https://c/x.jpg"}}"#.utf8)) : (200, [:], body)
        }
        let wav = WAV.encode([Float](repeating: 0.1, count: 10 * AudioClip.sampleRate))
        let results = try await client.similar(toClip: wav, seed: seed)
        let post = try #require(StubProtocol.requests.first { $0.url?.path == "/api/anysong/excerpt" })
        #expect(post.httpMethod == "POST")
        #expect(post.value(forHTTPHeaderField: "Content-Length") == String(wav.count))
        let items = URLComponents(url: post.url!, resolvingAgainstBaseURL: false)?.queryItems ?? []
        #expect(items.first { $0.name == "id" }?.value == "908604612")
        #expect(results.route == "excerpt")
        #expect(results.matches.first?.artworkURL != nil)
    }

    @Test func refusedClipThrowsItsMessage() async throws {
        let client = StubProtocol.client()
        StubProtocol.handler = { _ in (429, ["Retry-After": "10"], Data(#"{"ok":false,"error":"too many requests"}"#.utf8)) }
        await #expect(throws: SoundalikeError.rateLimited(retryAfter: 10)) {
            try await client.similar(toClip: WAV.encode([0.1]), seed: seed)
        }
    }

    @Test func theSongsLengthComesFromThePartService() async throws {
        let client = StubProtocol.client()
        StubProtocol.handler = { _ in (200, [:], Data(#"{"ok": true, "duration": 213, "min_s": 10, "max_s": 30}"#.utf8)) }
        #expect(await client.songPartLimits(deezerID: 3400077541) == SongPartLimits(duration: 213, minSeconds: 10, maxSeconds: 30))
        let request = try #require(partRequests.first)
        #expect(query(request) == ["id": "3400077541", "info": "1"])
        // The longest song the service cuts from.
        #expect(SoundalikeClient.parseSongPartLimits(Data(#"{"ok": true, "duration": 1200, "min_s": 10, "max_s": 30}"#.utf8))?.duration == 1200)
    }

    @Test func withoutTheSongsLengthThePickerTakesThePreview() async {
        let client = StubProtocol.client()
        let answers = [
            (404, #"{"ok": false, "error": "the song's length is unknown"}"#), (200, #"{"ok": false}"#),
            (200, #"{"ok": true, "duration": 12, "min_s": 10, "max_s": 30}"#), (502, ""),
            // Longer than the 1,200 s the service cuts from.
            (200, #"{"ok": true, "duration": 1500, "min_s": 10, "max_s": 30}"#),
        ]
        for (status, body) in answers {
            StubProtocol.handler = { _ in (status, [:], Data(body.utf8)) }
            #expect(await client.songPartLimits(deezerID: 3400077541) == nil)
        }
    }

    @Test func aPartOfTheWholeSong() async throws {
        let client = StubProtocol.client()
        let body = try fixture("song-part.json")
        StubProtocol.handler = { request in
            request.url?.host == "api.deezer.com" ? (200, [:], Data(#"{"isrc":"X","album":{"cover_big":"https://c/x.jpg"}}"#.utf8)) : (200, [:], body)
        }
        let results = try await client.songPart(seed: seed, deezerID: 908604612, part: PartSpan(start: 100, end: 125))
        let request = try #require(partRequests.first)
        #expect(query(request) == ["id": "908604612", "start": "100", "end": "125", "k": "20", "lang": "same"])
        #expect(results.route == "part")
        #expect(results.songPart == PartSpan(start: 100, end: 125))
        #expect(results.part == nil)
        #expect(results.unverified)
        #expect(results.seed == seed)
        #expect(results.matches.map(\.title) == ["STAY", "Take On Me"])
        #expect(results.matches.first?.artworkURL != nil)
    }

    @Test func aBusyPartServiceIsAskedTwiceMore() async throws {
        var client = StubProtocol.client()
        client.busyRetryDelay = 0.01
        let body = try fixture("song-part.json")
        StubProtocol.handler = { request in
            if request.url?.host == "api.deezer.com" { return (404, [:], Data()) }
            return StubProtocol.requests.filter { $0.url?.path == "/api/anysong/part" }.count < 3 ? (503, [:], Data()) : (200, [:], body)
        }
        let results = try await client.songPart(seed: seed, deezerID: 908604612, part: PartSpan(start: 100, end: 125))
        #expect(partRequests.count == 3)
        #expect(results.songPart == PartSpan(start: 100, end: 125))

        StubProtocol.handler = { _ in (503, [:], Data()) }
        await #expect(throws: SoundalikeError.server(503)) {
            try await client.songPart(seed: seed, deezerID: 908604612, part: PartSpan(start: 100, end: 125))
        }
    }

    @Test func noRecordingAndTooManyParts() async throws {
        let client = StubProtocol.client()
        StubProtocol.handler = { _ in (404, [:], Data(#"{"ok": false, "error": "no recording of this song could be found for that part"}"#.utf8)) }
        await #expect(throws: SoundalikeError.noRecording) {
            try await client.songPart(seed: seed, deezerID: 908604612, part: PartSpan(start: 100, end: 125))
        }
        StubProtocol.handler = { _ in (429, [:], Data(#"{"ok": false, "error": "too many requests"}"#.utf8)) }
        await #expect(throws: SoundalikeError.rateLimited(retryAfter: nil)) {
            try await client.songPart(seed: seed, deezerID: 908604612, part: PartSpan(start: 100, end: 125))
        }
        #expect(SoundalikeError.rateLimited(retryAfter: nil).errorDescription == "Too many requests. Try again in a minute.")
    }

    /// The results model with this song's whole-preview lists on screen. Its own first request is refused, so
    /// nothing goes into the history.
    @MainActor private func modelWithLists(_ client: SoundalikeClient) async throws -> (ResultsModel, SoundalikeResults) {
        let shown = try SoundalikeClient.parseMobile(try fixture("mobile-whole.json"), source: .spotify, sharedURL: nil)
        StubProtocol.handler = { _ in (500, [:], Data()) }
        let model = ResultsModel(client: client)
        model.load(seed: shown.seed)
        while case .loading = model.state { try await Task.sleep(for: .milliseconds(5)) }
        model.state = .loaded(shown)
        return (model, shown)
    }

    /// PR #137 review: a slow answer for the whole preview must not replace the part of the whole song asked
    /// for after it, nor its chip.
    @MainActor @Test func aNewerPartWinsOverAnOlderSlowerAnswer() async throws {
        let client = StubProtocol.client()
        let (model, shown) = try await modelWithLists(client)
        let whole = try fixture("mobile-whole.json")
        let song = try fixture("song-part.json")
        StubProtocol.handler = { request in
            if request.url?.path == "/api/anysong/part" { return (200, [:], song) }
            if request.url?.path == "/api/mobile/similar" { return (200, [:], whole) }
            return (404, [:], Data())
        }
        StubProtocol.delay = { request in request.url?.path == "/api/mobile/similar" ? 2 : 0 }
        let older = Task { try await model.match(nil) }
        try await Task.sleep(for: .milliseconds(200))
        try await model.match(.song(PartSpan(start: 100, end: 125)))
        await #expect(throws: CancellationError.self) { try await older.value }
        guard case .loaded(let results) = model.state else {
            Issue.record("no lists on screen")
            return
        }
        #expect(results.songPart == PartSpan(start: 100, end: 125))
        #expect(results.route == "part")
        #expect(results.unverified)
        #expect(PartRow.chip(for: results) == "Matching 1:40–2:05 of the song · unverified recording")
        // The song, and what the control was built from (no clips here), stay as the song's own answer made them.
        #expect(results.seed == shown.seed)
        #expect(results.parts == shown.parts)
    }

    /// A song whose length the part service knows but finds no recording of: the lists stay, and from then on the
    /// picker takes the preview without asking again.
    @MainActor @Test func noRecordingKeepsTheListsAndTurnsThePickerToThePreview() async throws {
        let client = StubProtocol.client()
        let (model, shown) = try await modelWithLists(client)
        StubProtocol.handler = { request in
            request.url?.query?.contains("info=1") == true
                ? (200, [:], Data(#"{"ok": true, "duration": 200, "min_s": 10, "max_s": 30}"#.utf8))
                : (404, [:], Data(#"{"ok": false, "error": "no recording of this song could be found for that part"}"#.utf8))
        }
        let lengths = { StubProtocol.requests.filter { $0.url?.query?.contains("info=1") == true }.count }
        #expect(await model.songPartLimits() == SongPartLimits(duration: 200))
        #expect(await model.songPartLimits() == SongPartLimits(duration: 200))
        #expect(lengths() == 1)
        await #expect(throws: SoundalikeError.noRecording) {
            try await model.match(.song(PartSpan(start: 100, end: 125)))
        }
        #expect(model.state == .loaded(shown))
        #expect(await model.songPartLimits() == nil)
        #expect(lengths() == 1)
    }
}

/// Against production: `SOUNDALIKE_LIVE=1 swift test --filter LiveTests`.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["SOUNDALIKE_LIVE"] == "1"))
struct LiveTests {
    @Test func previewPartIsEchoed() async throws {
        let seed = Seed(title: "Blinding Lights", artist: "The Weeknd", source: .spotify)
        let results = try await SoundalikeClient().similar(to: seed, k: 5, part: PartSpan(start: 10, end: 20))
        #expect(results.route == "mobile")
        #expect(results.part == PartSpan(start: 10, end: 20))
        #expect(results.parts != nil)
        #expect(results.seed.deezerID != nil)
        #expect(results.matches.contains { $0.previewURL != nil })
        let fresh = try await SoundalikeClient().previewURL(deezerID: try #require(results.seed.deezerID))
        #expect(fresh.host?.hasSuffix("dzcdn.net") == true)
        print("live: part \(results.part!.query), parts \(results.parts!), chip \(PartRow.chip(for: results) ?? "-")")
    }

    /// Agent-hub #454: a part of Manchild (Deezer 3400077541), 1:40–2:05 of the whole song, through the part service.
    @Test func manchildFromOneFortyToTwoOhFive() async throws {
        let client = SoundalikeClient()
        let limits = try #require(await client.songPartLimits(deezerID: 3400077541))
        #expect(limits.duration > 125)
        let seed = Seed(title: "Manchild", artist: "Sabrina Carpenter", source: .spotify, deezerID: 3400077541)
        let results = try await client.songPart(seed: seed, deezerID: 3400077541, part: PartSpan(start: 100, end: 125))
        #expect(results.route == "part")
        #expect(results.songPart == PartSpan(start: 100, end: 125))
        #expect(!results.matches.isEmpty)
        print("live: Manchild \(limits), \(results.matches.count) matches, chip \(PartRow.chip(for: results) ?? "-"), first \(results.matches.first.map { "\($0.title) — \($0.artist)" } ?? "-")")
    }
}
