import Foundation
import SoundalikeKit

/// Settings shared by the app and its extensions through the app group.
public enum SharedSettings {
    public static let appGroup = "group.app.yassin.soundalike"
    static var defaults: UserDefaults { UserDefaults(suiteName: appGroup) ?? .standard }

    /// The app results open in when the song did not come from a music app.
    public static var preferredApp: MusicSource {
        get { MusicSource(rawValue: defaults.string(forKey: "preferredApp") ?? "") ?? .spotify }
        set { defaults.set(newValue.rawValue, forKey: "preferredApp") }
    }
}

/// What the lists should follow instead of the whole preview.
public enum PartChoice: Sendable {
    /// Seconds of the 30-second preview (`part=`).
    case preview(PartSpan)
    /// Seconds of the whole song, cut by the part service (`GET /api/anysong/part`).
    case song(PartSpan)
    /// A clip of the listener's own audio as a WAV, sent once and not kept.
    case clip(wav: Data, info: ClipInfo)
}

/// Loads soundalikes for shared text or a known seed and exposes a `ResultsState`.
@MainActor
public final class ResultsModel: ObservableObject {
    @Published public var state: ResultsState = .loading(nil)
    @Published public var target: MusicSource = SharedSettings.preferredApp {
        didSet { if target != oldValue { SharedSettings.preferredApp = target } }
    }
    /// A one-line message from the host, for example why a link could not open.
    @Published public var notice: String?
    /// The app the user plays music in, set by the host (Spotify once it's connected). Results
    /// then open there, whichever app the song came from.
    public var preferred: MusicSource? {
        didSet { if let preferred { target = preferred } }
    }

    private let client: SoundalikeClient
    private var task: Task<Void, Never>?
    private var lastRequest: (() async throws -> SoundalikeResults)?
    /// The request for the song on screen, for another part of it.
    private var base: ((PartSpan?) async throws -> SoundalikeResults)?
    /// The part request in flight. A newer one, or another song, cancels it, so an older answer never replaces
    /// the lists or the chip of a newer one.
    private var partTask: Task<SoundalikeResults, Error>?
    /// What the part service can cut from the song on screen; `limits` is nil once it found no recording of it.
    private var wholeSong: (deezerID: Int, limits: SongPartLimits?)?

    public init(client: SoundalikeClient = SoundalikeClient()) {
        self.client = client
    }

    public func load(shared text: String) {
        guard let link = SharedLink.find(in: text) else {
            state = .failed(SoundalikeError.unsupportedLink.localizedDescription)
            return
        }
        if preferred == nil { target = link.source }
        let client = self.client
        let base: (PartSpan?) async throws -> SoundalikeResults = { part in try await client.similar(to: link, part: part) }
        self.base = base
        start(seed: nil) { try await base(nil) }
    }

    public func load(seed: Seed) {
        if preferred == nil, seed.source != .search { target = seed.source }
        let client = self.client
        let base: (PartSpan?) async throws -> SoundalikeResults = { part in try await client.similar(to: seed, part: part) }
        self.base = base
        start(seed: seed) { try await base(nil) }
    }

    /// What Match a part needs from this model. `allowsClips`: offer a clip from the microphone or a file when the
    /// server takes one (the app; not the share extension).
    public func partActions(allowsClips: Bool) -> PartActions {
        PartActions(
            match: { [weak self] choice in try await self?.match(choice) },
            songLimits: { [weak self] in await self?.songPartLimits() },
            allowsClips: allowsClips
        )
    }

    /// What the part service can cut from the whole song on screen (`?info=1`), kept for the song once known.
    /// Nil without a Deezer id, when the service doesn't answer (asked again next time), and, without asking
    /// again, once it found no recording of the song: Match a part then picks a part of the preview.
    public func songPartLimits() async -> SongPartLimits? {
        guard case .loaded(let current) = state, let id = current.seed.deezerID else { return nil }
        if let wholeSong, wholeSong.deezerID == id { return wholeSong.limits }
        let started = Date()
        let limits = await client.songPartLimits(deezerID: id)
        EventLog.record("part-info", ["ms": EventLog.ms(since: started), "ok": limits != nil, "duration": limits.map { Int($0.duration) } ?? 0])
        if let limits, case .loaded(let now) = state, now.seed.deezerID == id { wholeSong = (id, limits) }
        return limits
    }

    /// Lists for a part of the song on screen, or for the whole preview again (`nil`). The lists on screen
    /// stay until the new ones arrive; a failure is thrown to the caller and leaves them. A newer call, or another
    /// song, cancels this one, which then throws `CancellationError` and changes nothing. History keeps the
    /// song as it is: only the song is remembered, never a part or a clip.
    public func match(_ choice: PartChoice?) async throws {
        guard case .loaded(let current) = state, let base else { return }
        let client = self.client
        let started = Date()
        var fields: [String: Any] = [:]
        switch choice {
        case nil: fields["kind"] = "whole"
        case .preview(let span): fields["kind"] = "preview"; fields["part"] = span.query
        case .song(let span): fields["kind"] = "song"; fields["part"] = span.query
        case .clip(let wav, let info):
            fields["kind"] = info.source.rawValue
            fields["seconds"] = Int((info.end - info.start).rounded())
            fields["bytes"] = wav.count
        }
        partTask?.cancel()
        let task = Task { () async throws -> SoundalikeResults in
            switch choice {
            case nil: return try await base(nil)
            case .preview(let span): return try await base(span)
            case .song(let span):
                guard let id = current.seed.deezerID else { throw SoundalikeError.noRecording }
                return try await client.songPart(seed: current.seed, deezerID: id, part: span)
            case .clip(let wav, let info):
                var results = try await client.similar(toClip: wav, seed: current.seed)
                results.clip = info
                return results
            }
        }
        partTask = task
        do {
            var results = try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
            guard partTask == task, !Task.isCancelled else { throw CancellationError() }
            partTask = nil
            switch choice {
            case .song, .clip:
                // The part service and the engine answer for the clip: the control stays as the song's answer made it.
                results.parts = current.parts
            case .preview, nil:
                // Keep the control even if an answer lacks the limits.
                if results.parts == nil { results.parts = current.parts }
            }
            fields["ms"] = EventLog.ms(since: started)
            fields["route"] = results.route
            fields["ok"] = true
            switch choice {
            // An answer to part= without query.part is for the whole preview: the server ignored the part.
            case .preview: fields["echoed"] = results.part != nil
            case .song: fields["unverified"] = results.unverified
            case .clip, nil: break
            }
            EventLog.record("part", fields)
            state = .loaded(results)
        } catch {
            let latest = partTask == task
            if latest { partTask = nil }
            // Whatever a superseded or cancelled request ran into is no news for the caller.
            let outcome: any Error = latest && !Task.isCancelled ? error : CancellationError()
            if case .song = choice, outcome as? SoundalikeError == .noRecording, let id = current.seed.deezerID {
                wholeSong = (id, nil)
            }
            fields["ms"] = EventLog.ms(since: started)
            fields["ok"] = false
            fields["error"] = outcome is CancellationError ? "cancelled" : "\(outcome)"
            EventLog.record("part", fields)
            throw outcome
        }
    }

    public func retry() {
        guard let lastRequest else { return }
        start(seed: nil, lastRequest)
    }

    private func start(seed: Seed?, _ request: @escaping () async throws -> SoundalikeResults) {
        task?.cancel()
        partTask?.cancel()
        partTask = nil
        wholeSong = nil
        lastRequest = request
        state = .loading(seed)
        let started = Date()
        task = Task {
            do {
                let results = try await request()
                EventLog.record("results", [
                    "ms": EventLog.ms(since: started), "route": results.route, "count": results.matches.count,
                    "seed": "\(results.seed.title) — \(results.seed.artist)", "source": results.seed.source.rawValue,
                ])
                if !Task.isCancelled {
                    state = .loaded(results)
                    HistoryStore.shared.add(results.seed)
                }
            } catch is CancellationError {
            } catch {
                EventLog.record("results-failed", ["ms": EventLog.ms(since: started), "error": "\(error)"])
                if !Task.isCancelled { state = .failed(error.localizedDescription) }
            }
        }
    }
}
