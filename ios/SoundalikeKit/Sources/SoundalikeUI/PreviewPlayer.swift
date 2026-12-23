import AVFoundation
import Foundation
import SoundalikeKit

/// Plays Deezer's 30-second previews (or a span of one, or of a file the listener picked) one at a time.
/// Streams only; nothing is saved.
///
/// Starting pauses whatever else is playing (Spotify, Music). `stop()`, the end of a preview, or a preview that
/// can't play releases the audio session with `notifyOthersOnDeactivation`, so the other app may resume instead
/// of staying silenced; going from one preview straight to another keeps it. A preview address expires about 15
/// minutes after the answer that carried it; when playback fails, a new one is fetched from `/api/preview` and
/// tried once.
@MainActor
public final class PreviewPlayer: ObservableObject {
    @Published public private(set) var playingID: String?
    @Published public private(set) var loadingID: String?
    /// 0...1 through the preview, or through the span when one plays.
    @Published public private(set) var progress: Double = 0
    /// Seconds into the preview or file.
    @Published public private(set) var position: Double = 0
    /// Why the last play couldn't happen, and which play it was (`play(id:…)`), so the screen that started it shows it.
    @Published public var failure: Failure?

    public struct Failure: Equatable, Sendable {
        public let id: String
        public let message: String
    }

    private let client: SoundalikeClient
    private var player: AVPlayer?
    private var timeObserver: Any?
    private var endObserver: NSObjectProtocol?
    private var failObserver: NSObjectProtocol?
    private var statusObserver: NSKeyValueObservation?
    private var request: Request?
    /// Set from the moment a preview starts until the audio session is given back.
    private var holdsSession = false

    private struct Request {
        /// New for every play, so a lookup or a player callback of an earlier play never touches a later one,
        /// even of the same preview.
        let token = UUID()
        var id: String
        var deezerID: Int?
        var span: ClosedRange<Double>?
        var refreshed: Bool
    }

    public init(client: SoundalikeClient = SoundalikeClient()) {
        self.client = client
    }

    public func isActive(_ id: String) -> Bool { playingID == id || loadingID == id }

    /// Plays or stops a result's preview.
    public func toggle(_ match: Match) {
        if isActive(match.id) {
            stop()
        } else {
            Task { await play(id: match.id, url: match.previewURL, deezerID: match.deezerID) }
        }
    }

    /// `url`: the preview (or a local file); without one it is fetched by `deezerID`.
    /// `span`: seconds to play, else all of it.
    public func play(id: String, url: URL?, deezerID: Int?, span: ClosedRange<Double>? = nil) async {
        reset()
        failure = nil
        loadingID = id
        let request = Request(id: id, deezerID: deezerID, span: span, refreshed: url == nil)
        self.request = request
        var url = url
        if url == nil, let deezerID { url = try? await client.previewURL(deezerID: deezerID) }
        guard self.request?.token == request.token else { return }
        guard let url else {
            fail(request.token, "There's no preview of this song.")
            return
        }
        start(url)
    }

    /// Stops what plays and gives the audio back to the other app.
    public func stop() {
        reset()
        releaseSession()
    }

    private func start(_ url: URL) {
        guard let request else { return }
        let token = request.token
        clearPlayer()
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
        try? AVAudioSession.sharedInstance().setActive(true)
        #endif
        holdsSession = true
        let item = AVPlayerItem(url: url)
        if let span = request.span { item.forwardPlaybackEndTime = CMTime(seconds: span.upperBound, preferredTimescale: 600) }
        let player = AVPlayer(playerItem: item)
        self.player = player
        let itemID = ObjectIdentifier(item)
        statusObserver = item.observe(\.status) { [weak self] item, _ in
            guard item.status == .failed else { return }
            Task { @MainActor in self?.retry(token, itemID) }
        }
        timeObserver = player.addPeriodicTimeObserver(forInterval: CMTime(seconds: 0.1, preferredTimescale: 600), queue: .main) { [weak self] time in
            MainActor.assumeIsolated { self?.tick(token, time.seconds) }
        }
        endObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { if self?.request?.token == token { self?.stop() } }
        }
        // A failure once playing is reported here rather than through `status`.
        failObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemFailedToPlayToEndTime, object: item, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.retry(token, itemID) }
        }
        if let span = request.span, span.lowerBound > 0 {
            player.seek(to: CMTime(seconds: span.lowerBound, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
        }
        player.play()
    }

    private func tick(_ token: UUID, _ seconds: Double) {
        guard let request, request.token == token, seconds.isFinite else { return }
        position = seconds
        if let span = request.span {
            progress = min(max((seconds - span.lowerBound) / max(span.upperBound - span.lowerBound, 0.1), 0), 1)
        } else if let duration = player?.currentItem?.duration.seconds, duration.isFinite, duration > 0 {
            progress = min(seconds / duration, 1)
        }
        if loadingID == request.id, seconds > (request.span?.lowerBound ?? 0) {
            loadingID = nil
            playingID = request.id
        }
    }

    /// The address expired (Deezer answers 403): get a new one once. The audio session stays held meanwhile;
    /// `stop()` or a failure gives it back. Only the item playing now counts, so its status and its
    /// failed-to-play notice reporting one failure, or a callback of an earlier item, don't count twice.
    private func retry(_ token: UUID, _ item: ObjectIdentifier) {
        guard var request, request.token == token, player?.currentItem.map({ ObjectIdentifier($0) }) == item else { return }
        guard !request.refreshed, let deezerID = request.deezerID else {
            fail(token, "The preview didn't play. Try again in a moment.")
            return
        }
        request.refreshed = true
        self.request = request
        clearPlayer()
        loadingID = request.id
        playingID = nil
        Task {
            let fresh = try? await client.previewURL(deezerID: deezerID)
            guard self.request?.token == token else { return }
            if let fresh { start(fresh) } else { fail(token, "The preview didn't play. Try again in a moment.") }
        }
    }

    private func fail(_ token: UUID, _ message: String) {
        guard let request, request.token == token else { return }
        stop()
        failure = Failure(id: request.id, message: message)
    }

    /// Stops what plays and forgets it, keeping the audio session for what plays next.
    private func reset() {
        clearPlayer()
        request = nil
        playingID = nil
        loadingID = nil
        progress = 0
        position = 0
    }

    private func releaseSession() {
        guard holdsSession else { return }
        holdsSession = false
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    private func clearPlayer() {
        player?.pause()
        if let timeObserver { player?.removeTimeObserver(timeObserver) }
        if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
        if let failObserver { NotificationCenter.default.removeObserver(failObserver) }
        statusObserver?.invalidate()
        timeObserver = nil
        endObserver = nil
        failObserver = nil
        statusObserver = nil
        player = nil
    }
}
