import Foundation
import UserNotifications

/// Sends native macOS notifications when launched as a `.app` bundle; safe no-op under `swift run`.
@MainActor
final class NotificationManager {
    static let shared = NotificationManager()

    private let isBundledApp: Bool = {
        Bundle.main.bundleURL.pathExtension == "app" && Bundle.main.bundleIdentifier != nil
    }()

    private var requestedAuth = false

    func requestAuthorizationIfAvailable() {
        guard isBundledApp, !requestedAuth else { return }
        requestedAuth = true
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound, .badge]) { _, _ in }
    }

    func postPromptNotification(for prompt: PendingPromptRecord) {
        guard isBundledApp else { return }
        requestAuthorizationIfAvailable()

        let content = UNMutableNotificationContent()
        switch prompt.kind {
        case "reminder_due":
            content.title = "Reminder"
        case "confirm_event_closure":
            content.title = "Event Check-in"
        case "confirm_action":
            content.title = "Confirmation Needed"
        default:
            content.title = "Notes Bot"
        }
        content.body = prompt.message
        content.sound = .default

        let req = UNNotificationRequest(
            identifier: "notesbot-\(prompt.id)",
            content: content,
            trigger: nil
        )
        UNUserNotificationCenter.current().add(req) { _ in }
    }
}
