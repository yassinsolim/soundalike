import SoundalikeKit
import SwiftUI

/// "Match a part" under the seed: shown only when the answer on screen has `query.parts`. Its one picker opens on
/// the whole song, cut by the part service (`GET /api/anysong/part`), and picks a part of the 30-second preview
/// (`part=`) only when the service can't cut this song. When the server also takes clips (`query.parts.excerpt`)
/// and the host allows it, "Your own audio" beside it matches a clip from the microphone or a file.
struct PartRow: View {
    let results: SoundalikeResults
    let limits: PartLimits
    @ObservedObject var player: PreviewPlayer
    let actions: PartActions
    @State private var showsPanel = false
    @State private var resetting = false
    @State private var failure: String?
    #if os(iOS)
    @State private var clipSource: ClipSource?
    #endif

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Button { showsPanel = true } label: {
                    HStack(spacing: 6) {
                        Label("Match a part", systemImage: "waveform.path.ecg")
                            .font(.subheadline.weight(.semibold))
                        BetaBadge()
                    }
                }
                .buttonStyle(.bordered)
                .buttonBorderShape(.capsule)
                #if os(iOS)
                if !clipLengths.isEmpty {
                    Menu {
                        Button("Listen to this part", systemImage: "mic.fill") { open(.listen) }
                        Button("From a file", systemImage: "doc.badge.plus") { open(.file) }
                    } label: {
                        Label("Your own audio", systemImage: "mic")
                            .font(.subheadline.weight(.semibold))
                    }
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.capsule)
                    .accessibilityHint("Match a part you play out loud or pick from a file")
                }
                #endif
            }
            if let chip {
                HStack(spacing: 8) {
                    Text(chip).font(.footnote.weight(.semibold)).lineLimit(2)
                    Spacer(minLength: 4)
                    if resetting {
                        ProgressView().controlSize(.small)
                    } else {
                        Button("Whole preview") { wholePreview() }
                            .font(.footnote.weight(.semibold))
                            .buttonStyle(.borderless)
                            .accessibilityHint("Match the whole preview again")
                    }
                }
                .padding(.horizontal, 12).padding(.vertical, 8)
                .background(Color.accentColor.opacity(0.12), in: Capsule())
            }
            if let failure {
                Text(failure).font(.footnote).foregroundStyle(.red)
            }
        }
        .sheet(isPresented: $showsPanel) {
            PartPanel(results: results, limits: limits, player: player, actions: actions)
        }
        #if os(iOS)
        .sheet(item: $clipSource) { source in
            ClipSheet(source: source, lengths: clipLengths, player: player, match: actions.match)
        }
        #endif
    }

    /// "Matching 1:40–2:05 of the song", "… of the preview", or "Matching your clip (0:00–0:20 of your file)".
    var chip: String? { Self.chip(for: results) }

    nonisolated static func chip(for results: SoundalikeResults) -> String? {
        if let clip = results.clip {
            return "Matching your clip (\(timeLabel(clip.start))–\(timeLabel(clip.end)) of your \(clip.source == .file ? "file" : "recording"))"
        }
        if let song = results.songPart {
            return "Matching \(timeLabel(song.start))–\(timeLabel(song.end)) of the song" + (results.unverified ? " · unverified recording" : "")
        }
        guard let part = results.part else { return nil }
        return "Matching " + PartTimeline.preview(results.parts ?? PartLimits()).describe(part)
    }

    /// The clip lengths the server takes, or none when it takes no clips or the host offers none.
    private var clipLengths: [Double] { Self.clipLengths(limits, allowsClips: actions.allowsClips) }

    nonisolated static func clipLengths(_ limits: PartLimits, allowsClips: Bool) -> [Double] {
        guard allowsClips, let excerpt = limits.excerpt else { return [] }
        return AudioClip.lengths(for: excerpt)
    }

    #if os(iOS)
    private func open(_ source: ClipSource) {
        player.stop()
        clipSource = source
    }
    #endif

    private func wholePreview() {
        resetting = true
        failure = nil
        player.stop()
        Task {
            do {
                try await actions.match(nil)
            } catch is CancellationError {
            } catch {
                failure = error.localizedDescription
            }
            resetting = false
        }
    }
}

/// The bar a part is picked on: the whole song, cut by the part service, or the 30-second preview.
struct PartTimeline: Equatable {
    enum Kind: Equatable { case song, preview }

    let kind: Kind
    /// Seconds on the bar.
    let total: Double
    /// The shortest and longest part the server takes here, for typed parts, the hint and dragged edges.
    let shortest: Double
    let longest: Double
    /// The lengths offered as buttons, shortest first, on the 5-second grid within those.
    let lengths: [Double]
    /// Where the bar starts in the song when its times are song times; nil shows preview times.
    let offset: Double?

    static let step: Double = 5

    /// 10 to 30 seconds of the whole song (within what the part service takes), times from 0:00.
    static func song(_ song: SongPartLimits) -> PartTimeline {
        let longest = min(song.maxSeconds, song.duration)
        let lengths = stride(from: 10.0, through: 30, by: step).filter { $0 >= song.minSeconds && $0 <= longest }
        return PartTimeline(
            kind: .song, total: song.duration, shortest: song.minSeconds, longest: longest,
            lengths: lengths.isEmpty ? [song.minSeconds] : lengths, offset: 0
        )
    }

    /// 10 to 20 seconds of the preview (within `query.parts`; longer only when the server's shortest part is), in
    /// song times only when the server says where the preview starts: the song's length isn't known here, so the
    /// usual 0:48 is never assumed.
    static func preview(_ limits: PartLimits) -> PartTimeline {
        let longest = min(limits.maxSeconds, limits.previewSeconds, max(20, limits.minSeconds))
        let lengths = [10.0, 15, 20].filter { $0 >= limits.minSeconds && $0 <= longest }
        return PartTimeline(
            kind: .preview, total: limits.previewSeconds, shortest: limits.minSeconds, longest: longest,
            lengths: lengths.isEmpty ? [limits.minSeconds] : lengths, offset: limits.songOffset
        )
    }

    /// A second of the bar as shown: m:ss of the song, or of the preview.
    func label(_ seconds: Double) -> String { timeLabel(seconds + (offset ?? 0)) }

    /// "1:40–2:05", what the exact field shows and takes.
    func text(_ span: PartSpan) -> String { "\(label(span.start))–\(label(span.end))" }

    /// "1:40–2:05 of the song", or "0:10–0:25 of the preview" when the preview's place in the song is unknown.
    func describe(_ span: PartSpan) -> String { text(span) + " of the " + (offset == nil ? "preview" : "song") }

    /// The part shown first: the one the lists are for when the bar takes it, else 15 s a third of the way into
    /// the song, or 0:10–0:20 of the preview.
    func initial(_ matched: PartSpan?) -> PartSpan {
        if let matched { return accepts(matched) ? matched : fit(matched) }
        switch kind {
        case .song:
            let length = lengths.contains(15) ? 15 : shortest
            let start = (total - length) / 3
            return fit(PartSpan(start: start, end: start + length))
        case .preview:
            return fit(PartSpan(start: 10, end: 10 + shortest))
        }
    }

    /// The nearest span the bar takes: on the grid, between the shortest and longest part, inside the bar.
    func fit(_ span: PartSpan) -> PartSpan {
        let length = min(max(snap(span.length), shortest), longest)
        let start = min(max(snap(span.start), 0), max(total - length, 0))
        return PartSpan(start: start, end: start + length)
    }

    /// Inside the bar, and between the shortest and longest part.
    func accepts(_ span: PartSpan) -> Bool {
        span.start >= 0 && span.end <= total + 0.001 && span.length >= shortest - 0.001 && span.length <= longest + 0.001
    }

    /// A part typed as "1:40–2:05", "100-125" or "1:40 to 2:05", or only its start ("1:40", keeping `current`'s
    /// length), in the times the bar shows. Whole seconds, kept off the grid; nil when the bar doesn't take it.
    func typed(_ text: String, keeping current: PartSpan) -> PartSpan? {
        let pieces = text.lowercased()
            .replacingOccurrences(of: "to", with: "-")
            .components(separatedBy: CharacterSet(charactersIn: "-–—−"))
            .map { $0.trimmingCharacters(in: .whitespaces) }
        guard (1...2).contains(pieces.count), !pieces.contains(where: \.isEmpty) else { return nil }
        let times = pieces.compactMap(Self.seconds)
        guard times.count == pieces.count else { return nil }
        let start = (times[0] - (offset ?? 0)).rounded()
        let end = times.count == 2 ? (times[1] - (offset ?? 0)).rounded() : start + current.length
        let span = PartSpan(start: start, end: end)
        return accepts(span) ? span : nil
    }

    /// What the exact field takes, shown when it can't use what was typed.
    var typingHint: String {
        "Type \(Int(shortest)) to \(Int(longest)) seconds between \(label(0)) and \(label(total)), like \(text(initial(nil)))."
    }

    /// "1:40" or "100" in seconds.
    static func seconds(_ text: String) -> Double? {
        let fields = text.split(separator: ":", omittingEmptySubsequences: false)
        switch fields.count {
        case 1:
            guard let seconds = Double(fields[0]), seconds.isFinite, seconds >= 0 else { return nil }
            return seconds
        case 2:
            guard let minutes = Int(fields[0]), minutes >= 0, let seconds = Double(fields[1]), seconds >= 0, seconds < 60 else { return nil }
            return Double(minutes) * 60 + seconds
        default:
            return nil
        }
    }

    private func snap(_ seconds: Double) -> Double { (seconds / Self.step).rounded() * Self.step }
}

struct BetaBadge: View {
    var body: some View {
        Text("BETA").font(.caption2.weight(.heavy))
            .padding(.horizontal, 5).padding(.vertical, 2)
            .background(.orange.opacity(0.2), in: Capsule())
            .foregroundStyle(.orange)
            .accessibilityLabel("beta")
    }
}

/// The one picker. It opens on the whole song when the part service can cut it (`?info=1`), and on the 30-second
/// preview, with "Play this part", when it can't, when the song has no Deezer id, or once a part of the whole song
/// found no recording of it.
struct PartPanel: View {
    let results: SoundalikeResults
    let limits: PartLimits
    @ObservedObject var player: PreviewPlayer
    let actions: PartActions
    @Environment(\.dismiss) private var dismiss
    /// Nil while the song's length is asked for.
    @State private var timeline: PartTimeline?
    /// Why the preview is offered instead of the whole song.
    @State private var notice: String?
    @State private var span = PartSpan(start: 0, end: 0)
    @State private var exact = ""
    @State private var exactRefused = false
    @FocusState private var typing: Bool
    @State private var working: Task<Void, Never>?
    @State private var failure: String?

    static let playerID = "match-a-part"

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text(intro).font(.subheadline).foregroundStyle(.secondary)
                    if let timeline {
                        picker(timeline)
                    } else {
                        HStack(spacing: 10) {
                            ProgressView()
                            Text("Loading the song's length…").foregroundStyle(.secondary)
                        }
                    }
                    if working != nil {
                        HStack(spacing: 10) {
                            ProgressView()
                            Text(timeline?.kind == .song ? "Finding a recording and matching this part…" : "Finding soundalikes for this part…")
                                .foregroundStyle(.secondary)
                        }
                    }
                    if let failure {
                        Text(failure).font(.subheadline).foregroundStyle(.red)
                    }
                }
                .padding()
                // The part being matched stays the one shown.
                .disabled(working != nil)
                .onChange(of: span) { _, span in
                    // What plays must be what is shown.
                    if player.isActive(Self.playerID) { player.stop() }
                    if let timeline { exact = timeline.text(span) }
                    exactRefused = false
                }
                .onChange(of: player.failure) { _, failed in
                    // Shown here: the results' toast is behind this sheet.
                    guard let failed, failed.id == Self.playerID else { return }
                    failure = failed.message
                    player.failure = nil
                }
            }
            .navigationTitle("Match a part")
            .navigationBarTitleDisplayModeInline()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if let working {
                        Button("Cancel") { working.cancel() }
                    } else {
                        Button("Close") { dismiss() }
                    }
                }
                ToolbarItem(placement: .principal) {
                    HStack(spacing: 6) { Text("Match a part").font(.headline); BetaBadge() }
                }
            }
        }
        .presentationDetents([.medium, .large])
        .interactiveDismissDisabled(working != nil)
        .task { await openPicker() }
        .onDisappear {
            working?.cancel()
            player.stop()
        }
    }

    private var intro: String {
        if let notice { return notice }
        if timeline?.kind == .preview { return "Soundalike hears a 30-second preview. Pick the part of it you care about." }
        return "Pick any part of the whole song. Soundalike finds a recording, checks it is the preview's, and matches that part in a few seconds; nothing is stored."
    }

    @ViewBuilder
    private func picker(_ timeline: PartTimeline) -> some View {
        let playing = player.isActive(Self.playerID)
        let example = timeline.text(timeline.initial(nil))
        SpanBar(
            total: timeline.total, span: $span, step: PartTimeline.step, lengths: timeline.lengths,
            shortest: timeline.shortest, longest: timeline.longest, label: timeline.label,
            title: timeline.kind == .song ? "Part of the whole song to match" : "Part of the preview to match",
            playhead: timeline.kind == .preview && playing ? player.position : nil
        )
        Text(timeline.describe(span) + " · \(Int(span.length.rounded())) s")
            .font(.subheadline.monospacedDigit().weight(.semibold))
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                TextField("Exact part, like \(example)", text: $exact)
                    .textFieldStyle(.roundedBorder)
                    .font(.body.monospacedDigit())
                    .focused($typing)
                    .exactTimeEntry()
                    .onSubmit { setExact(timeline) }
                    .accessibilityLabel("Exact part")
                    .accessibilityHint("Type its start and end, like \(example)")
                Button("Set") { setExact(timeline) }
                    .buttonStyle(.bordered)
            }
            if exactRefused {
                Text(timeline.typingHint).font(.footnote).foregroundStyle(.red)
            }
        }
        HStack {
            if timeline.kind == .preview {
                Button(playing ? "Stop" : "Play this part", systemImage: playing ? "stop.fill" : "play.fill") { togglePart() }
                    .buttonStyle(.bordered)
                    .disabled(results.seed.deezerID == nil)
            }
            Spacer()
            Button("Apply") { apply(timeline) }
                .buttonStyle(.borderedProminent)
                .disabled(span == matched(timeline) && exact == timeline.text(span))
        }
        if timeline.kind == .song, results.unverified, results.songPart != nil {
            Text("The part on screen was cut from a recording Soundalike couldn't check against the preview, so it may sit a little earlier or later than you picked.")
                .font(.footnote).foregroundStyle(.secondary)
        }
        if timeline.kind == .preview, timeline.offset != nil {
            Text("Song times assume the preview sits where previews usually do; in a few songs it is elsewhere.")
                .font(.footnote).foregroundStyle(.secondary)
        }
    }

    /// The part the lists on screen are for, on this bar.
    private func matched(_ timeline: PartTimeline) -> PartSpan? {
        timeline.kind == .song ? results.songPart : results.part
    }

    private func openPicker() async {
        guard timeline == nil else { return }
        if results.seed.deezerID != nil {
            if let song = await actions.songLimits() {
                show(.song(song), around: results.songPart)
                return
            }
            if Task.isCancelled { return }
            notice = "Parts of the whole song aren't available right now. Pick the part of the 30-second preview you care about."
        }
        show(.preview(limits), around: results.part)
    }

    private func show(_ timeline: PartTimeline, around matched: PartSpan?) {
        self.timeline = timeline
        span = timeline.initial(matched)
        exact = timeline.text(span)
        exactRefused = false
    }

    /// Takes the Exact part field's text as the part; nil, with the hint shown, when the bar doesn't take it.
    @discardableResult
    private func setExact(_ timeline: PartTimeline) -> PartSpan? {
        guard let typed = timeline.typed(exact, keeping: span) else {
            exactRefused = true
            return nil
        }
        typing = false
        span = typed
        exact = timeline.text(typed)
        exactRefused = false
        return typed
    }

    private func togglePart() {
        if player.isActive(Self.playerID) {
            player.stop()
        } else {
            let span = span
            failure = nil
            Task { await player.play(id: Self.playerID, url: nil, deezerID: results.seed.deezerID, span: span.start...span.end) }
        }
    }

    private func apply(_ timeline: PartTimeline) {
        // A part typed but not set yet is the one meant; text the bar doesn't take shows the hint and applies nothing.
        guard let span = exact == timeline.text(self.span) ? self.span : setExact(timeline), span != matched(timeline) else { return }
        player.stop()
        typing = false
        failure = nil
        working = Task {
            do {
                try await actions.match(timeline.kind == .song ? .song(span) : .preview(span))
                working = nil
                dismiss()
            } catch is CancellationError {
                working = nil
            } catch SoundalikeError.noRecording where timeline.kind == .song {
                working = nil
                // The service knew the song's length but found no recording of it: the preview is picked instead.
                notice = "\(SoundalikeError.noRecording.localizedDescription) Pick the part of the 30-second preview you care about."
                show(.preview(limits), around: results.part)
            } catch {
                working = nil
                failure = error.localizedDescription
            }
        }
    }
}

/// A bar of the song, the preview or a file with the part on it: drag the part, drag an edge, or tap elsewhere to
/// move it there. The part stays on a grid of `step` seconds and is one of `lengths` long, or in between (from
/// `shortest` to `longest`) when an edge is dragged; −5 s and +5 s move it by exactly 5 seconds.
struct SpanBar: View {
    let total: Double
    @Binding var span: PartSpan
    let step: Double
    let lengths: [Double]
    /// The shortest and longest part a dragged edge makes; the shortest and longest of `lengths` when nil.
    var shortest: Double? = nil
    var longest: Double? = nil
    let label: (Double) -> String
    /// What the bar is, for VoiceOver.
    let title: String
    let playhead: Double?
    @State private var mode: Mode?
    @State private var origin = PartSpan(start: 0, end: 0)

    enum Mode { case move, start, end, place }

    private var minLength: Double { shortest ?? lengths.min() ?? 10 }
    private var maxLength: Double { min(longest ?? lengths.max() ?? 20, total) }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            GeometryReader { geo in
                let width = geo.size.width
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.18))
                    RoundedRectangle(cornerRadius: 8).fill(Color.accentColor.opacity(0.3))
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.accentColor, lineWidth: 2))
                        .frame(width: max(x(span.end, width) - x(span.start, width), 12))
                        .offset(x: x(span.start, width))
                    Capsule().fill(Color.accentColor).frame(width: 5, height: 26).offset(x: x(span.start, width) + 4)
                    Capsule().fill(Color.accentColor).frame(width: 5, height: 26).offset(x: x(span.end, width) - 9)
                    if let playhead {
                        Rectangle().fill(Color.primary).frame(width: 2).offset(x: x(min(max(playhead, 0), total), width) - 1)
                    }
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in changed(value, width: width) }
                        .onEnded { value in
                            if mode == .place { place(at: Double(value.location.x / width) * total) }
                            mode = nil
                        }
                )
            }
            .frame(height: 48)
            .accessibilityElement()
            .accessibilityLabel(title)
            .accessibilityValue("\(label(span.start)) to \(label(span.end))")
            .accessibilityAdjustableAction { direction in
                move(by: direction == .increment ? step : -step)
            }
            HStack {
                Text(label(0))
                Spacer()
                Text(label(total))
            }
            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            HStack(spacing: 8) {
                Button("−5 s") { move(by: -5) }
                    .disabled(span.start <= 0)
                    .accessibilityLabel("Earlier by 5 seconds")
                Button("+5 s") { move(by: 5) }
                    .disabled(span.end >= total)
                    .accessibilityLabel("Later by 5 seconds")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            HStack(spacing: 6) {
                Text("Length").font(.caption).foregroundStyle(.secondary)
                ForEach(lengths, id: \.self) { length in
                    let chosen = abs(span.length - length) < 0.01
                    Button("\(Int(length)) s") { setLength(length) }
                        .tint(chosen ? .accentColor : .secondary)
                        .accessibilityLabel("\(Int(length)) seconds long")
                        .accessibilityAddTraits(chosen ? .isSelected : [])
                }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
    }

    private func x(_ seconds: Double, _ width: CGFloat) -> CGFloat { CGFloat(seconds / max(total, 1)) * width }

    private func snap(_ value: Double) -> Double { (value / step).rounded() * step }

    private func changed(_ value: DragGesture.Value, width: CGFloat) {
        let seconds = { (points: CGFloat) in Double(points / width) * total }
        if mode == nil {
            origin = span
            let at = value.startLocation.x
            let startX = x(span.start, width), endX = x(span.end, width), middle = (startX + endX) / 2
            // An edge takes at most a third of the part, so a narrow part (10 s of a long song) keeps a middle to
            // move it by.
            let reach = min(22, (endX - startX) / 3)
            if abs(at - startX) <= reach, at <= middle { mode = .start }
            else if abs(at - endX) <= reach, at >= middle { mode = .end }
            else if at > startX, at < endX { mode = .move }
            else { mode = .place }
        }
        let delta = seconds(value.translation.width)
        switch mode {
        case .move:
            let start = min(max(snap(origin.start + delta), 0), total - origin.length)
            span = PartSpan(start: start, end: start + origin.length)
        case .start:
            let start = min(max(snap(origin.start + delta), max(0, origin.end - maxLength)), origin.end - minLength)
            span = PartSpan(start: start, end: origin.end)
        case .end:
            let end = max(min(snap(origin.end + delta), min(total, origin.start + maxLength)), origin.start + minLength)
            span = PartSpan(start: origin.start, end: end)
        case .place:
            if abs(value.translation.width) > 8 { mode = .move; origin = span }
        case nil:
            break
        }
    }

    private func place(at seconds: Double) {
        let length = span.length
        let start = min(max(snap(seconds - length / 2), 0), total - length)
        span = PartSpan(start: start, end: start + length)
    }

    private func move(by seconds: Double) {
        let length = span.length
        let start = min(max(span.start + seconds, 0), total - length)
        span = PartSpan(start: start, end: start + length)
    }

    private func setLength(_ length: Double) {
        let start = min(span.start, max(total - length, 0))
        span = PartSpan(start: start, end: min(start + length, total))
    }
}

extension View {
    func navigationBarTitleDisplayModeInline() -> some View {
        #if os(iOS)
        navigationBarTitleDisplayMode(.inline)
        #else
        self
        #endif
    }

    /// A keyboard for times such as 1:40-2:05.
    func exactTimeEntry() -> some View {
        #if os(iOS)
        keyboardType(.numbersAndPunctuation)
            .textInputAutocapitalization(.never)
            .autocorrectionDisabled()
        #else
        autocorrectionDisabled()
        #endif
    }
}
