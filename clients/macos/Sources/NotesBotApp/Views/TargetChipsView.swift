import SwiftUI

struct TargetChipsView: View {
    @Environment(AppState.self) private var appState
    let pointers: [String]
    var onUnlink: ((String) -> Void)? = nil

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(pointers, id: \.self) { ptr in
                    targetChip(for: ptr)
                }
            }
        }
    }

    @ViewBuilder
    private func targetChip(for pointer: String) -> some View {
        let style = chipStyle(for: pointer)
        let label = appState.targetDisplayLabel(for: pointer)

        HStack(spacing: 4) {
            Button {
                appState.jump(toPointer: pointer)
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: style.icon)
                        .font(.caption2)
                        .foregroundStyle(style.color)
                    Text(label)
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(.primary.opacity(0.88))
                        .lineLimit(1)
                }
            }
            .buttonStyle(.plain)
            .help("Open \(pointer)")

            if let onUnlink {
                Button {
                    onUnlink(pointer)
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 8, weight: .bold))
                        .foregroundStyle(.secondary)
                        .padding(2)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .help("Unlink \(pointer)")
            }
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(style.color.opacity(0.1))
        .clipShape(Capsule())
        .overlay(
            Capsule()
                .stroke(style.color.opacity(0.28), lineWidth: 0.75)
        )
    }

    private func chipStyle(for pointer: String) -> (icon: String, color: Color) {
        let resolved = appState.canonicalPointer(for: pointer)
        if resolved.hasPrefix("todo:") { return ("checkmark.square", .green) }
        if resolved.hasPrefix("event:") { return ("calendar", .teal) }
        if resolved.hasPrefix("page:") { return ("doc.text", .blue) }
        if resolved.hasPrefix("book:") { return ("book.closed", .indigo) }
        if resolved.hasPrefix("shelf:") { return ("folder", .purple) }
        if resolved.hasPrefix("rem:") { return ("bell", .orange) }
        return ("link", .secondary)
    }
}
