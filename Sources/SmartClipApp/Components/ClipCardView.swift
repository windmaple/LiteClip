import SmartClipCore
import SwiftUI

struct ClipCardView: View {
    let clip: ViralClipCandidate
    let isSelected: Bool
    let onSelect: () -> Void

    private var scoreColor: Color {
        if clip.score >= 88 { return Color(red: 0.24, green: 0.96, blue: 0.49) }
        if clip.score >= 75 { return Color(red: 0.16, green: 0.80, blue: 0.98) }
        return Color(red: 1.0, green: 0.78, blue: 0.22)
    }

    var body: some View {
        Button(action: onSelect) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(alignment: .top, spacing: 12) {
                    // Virality Score Ring
                    ZStack {
                        Circle()
                            .stroke(Color.white.opacity(0.10), lineWidth: 4.5)
                        Circle()
                            .trim(from: 0, to: CGFloat(clip.score) / 100.0)
                            .stroke(scoreColor, style: StrokeStyle(lineWidth: 4.5, lineCap: .round))
                            .rotationEffect(.degrees(-90))
                        VStack(spacing: -2) {
                            Text("\(clip.score)")
                                .font(.system(size: 16, weight: .black, design: .rounded))
                                .foregroundColor(.white)
                            Text("VIRAL")
                                .font(.system(size: 7.5, weight: .bold))
                                .foregroundColor(scoreColor)
                        }
                    }
                    .frame(width: 48, height: 48)

                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 6) {
                            Text("#\(clip.rank)")
                                .font(.system(size: 10.5, weight: .heavy, design: .rounded))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(scoreColor.opacity(0.18))
                                .foregroundColor(scoreColor)
                                .clipShape(Capsule())

                            Text(clip.formattedDuration)
                                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                .foregroundColor(.white.opacity(0.75))

                            Spacer()

                            if clip.exportedVideoPath != nil {
                                Label("MP4", systemImage: "checkmark.circle.fill")
                                    .font(.system(size: 10, weight: .bold))
                                    .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
                            } else {
                                Text("Draft")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundColor(.orange)
                            }
                        }

                        Text(clip.title)
                            .font(.system(size: 13.5, weight: .bold))
                            .foregroundColor(.white)
                            .lineLimit(2)
                            .multilineTextAlignment(.leading)

                        Text(clip.formattedRange)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundColor(.white.opacity(0.48))
                    }
                }

                // Mini 4-pillar virality bars
                HStack(spacing: 6) {
                    miniPillar("Hook", clip.breakdown.hook)
                    miniPillar("Flow", clip.breakdown.flow)
                    miniPillar("Engage", clip.breakdown.engagement)
                    miniPillar("Share", clip.breakdown.shareability)
                }
            }
            .padding(12)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(isSelected ? Color.white.opacity(0.11) : Color.white.opacity(0.045))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(isSelected ? scoreColor.opacity(0.85) : Color.white.opacity(0.08), lineWidth: isSelected ? 1.5 : 1)
            )
        }
        .buttonStyle(.plain)
    }

    private func miniPillar(_ label: String, _ value: Int) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                    .font(.system(size: 9, weight: .medium))
                    .foregroundColor(.white.opacity(0.55))
                Spacer()
                Text("\(value)")
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundColor(.white.opacity(0.85))
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.white.opacity(0.1))
                    Capsule()
                        .fill(scoreColor.opacity(0.85))
                        .frame(width: geo.size.width * CGFloat(value) / 100.0)
                }
            }
            .frame(height: 3.5)
        }
    }
}
