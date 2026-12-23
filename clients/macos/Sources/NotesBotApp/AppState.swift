import Foundation
import Observation

enum NavSection: String, CaseIterable, Identifiable {
    case command = "Command"
    case library = "Library"
    case calendar = "Calendar"
    case todos = "To-dos"
    case reminders = "Reminders"
    case settings = "Settings"

    var id: String { rawValue }

    var symbol: String {
        switch self {
        case .command: return "terminal"
        case .library: return "books.vertical"
        case .calendar: return "calendar"
        case .todos: return "checklist"
        case .reminders: return "bell"
        case .settings: return "gearshape"
        }
    }
}

struct TurnHistoryEntry: Identifiable, Sendable {
    let id = UUID()
    let userMessage: String
    let response: AgentResponse
    let timestamp = Date()
}

@MainActor
@Observable
final class AppState {
    var serverURL: String {
        didSet {
            UserDefaults.standard.set(serverURL, forKey: "notes_bot_server_url")
            client = CoreClient(baseURLString: serverURL)
        }
    }

    var selectedSection: NavSection = .command
    var isConnected = false
    var isStartingCore = false
    var isBusy = false
    var errorMessage: String?
    var statusBanner: String?

    var health: HealthResponse?
    var settings: RuntimeSettings?

    var shelves: [ShelfRecord] = []
    var books: [BookRecord] = []
    var pages: [PageRecord] = []
    var events: [EventRecord] = []
    var todos: [TodoRecord] = []
    var reminders: [ReminderRecord] = []
    var pendingPrompts: [PendingPromptRecord] = []

    var commandHistory: [TurnHistoryEntry] = []
    var activePromptFromTurn: AgentPrompt?

    let processManager = CoreProcessManager()
    private(set) var client: CoreClient
    private var sseTask: Task<Void, Never>?
    private var healthPollTask: Task<Void, Never>?
    private var started = false

    var llmReachable: Bool? {
        guard isConnected, let h = health else { return nil }
        return h.llmReachable
    }

    var llmStatusLabel: String {
        guard let reachable = llmReachable else { return "LLM: —" }
        return reachable ? "LLM: Ready" : "LLM: Offline"
    }

    init() {
        let saved = UserDefaults.standard.string(forKey: "notes_bot_server_url")
            ?? "http://127.0.0.1:7420"
        self.serverURL = saved
        self.client = CoreClient(baseURLString: saved)
    }

    func start() {
        NotificationManager.shared.requestAuthorizationIfAvailable()
        guard !started else { return }
        started = true
        Task { await bootAndConnect() }
    }

    func stop() {
        sseTask?.cancel()
        sseTask = nil
        healthPollTask?.cancel()
        healthPollTask = nil
    }

    func shutdown() {
        stop()
        processManager.stopIfOwned()
    }

    func reconnect() {
        stop()
        started = false
        start()
    }

    private func bootAndConnect() async {
        isStartingCore = true
        errorMessage = nil
        let ready = await processManager.ensureRunning(baseURL: client.baseURL)
        isStartingCore = false
        if ready {
            await refreshAll()
            startSSELoop()
            startHealthPollLoop()
        } else {
            isConnected = false
            let logHint = processManager.lastLogPath.map { " (log: \($0))" } ?? ""
            errorMessage = "Could not start or reach notes-core at \(serverURL)\(logHint)."
        }
    }

    func refreshAll() async {
        do {
            async let healthTask = client.health()
            async let settingsTask = client.getSettings()
            async let shelvesTask = client.listShelves()
            async let booksTask = client.listBooks()
            async let pagesTask = client.listPages()
            async let eventsTask = client.listEvents()
            async let todosTask = client.listTodos()
            async let remindersTask = client.listReminders()
            async let promptsTask = client.listPrompts(status: "open")

            let (h, s, sh, b, p, e, t, r, pr) = try await (
                healthTask, settingsTask, shelvesTask, booksTask,
                pagesTask, eventsTask, todosTask, remindersTask, promptsTask
            )
            health = h
            settings = s
            shelves = sh
            books = b
            pages = p
            events = e
            todos = t
            reminders = r
            pendingPrompts = pr
            isConnected = true
            errorMessage = nil
        } catch {
            isConnected = false
            errorMessage = "Cannot reach notes-core at \(serverURL): \(error.localizedDescription)"
        }
    }

    func refreshDataOnly() async {
        do {
            async let shelvesTask = client.listShelves()
            async let booksTask = client.listBooks()
            async let pagesTask = client.listPages()
            async let eventsTask = client.listEvents()
            async let todosTask = client.listTodos()
            async let remindersTask = client.listReminders()
            async let promptsTask = client.listPrompts(status: "open")

            let (sh, b, p, e, t, r, pr) = try await (
                shelvesTask, booksTask, pagesTask, eventsTask, todosTask, remindersTask, promptsTask
            )
            shelves = sh
            books = b
            pages = p
            events = e
            todos = t
            reminders = r
            pendingPrompts = pr
            isConnected = true
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    // MARK: - SSE Live Updates

    private func startHealthPollLoop() {
        healthPollTask?.cancel()
        healthPollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(15))
                guard !Task.isCancelled, let self else { return }
                await self.refreshHealthOnly()
            }
        }
    }

    func refreshHealthOnly() async {
        do {
            health = try await client.health()
            isConnected = true
        } catch {
            isConnected = false
            health = nil
        }
    }

    private func startSSELoop() {
        sseTask?.cancel()
        sseTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let stream = self.client.streamEvents()
                do {
                    for try await ev in stream {
                        if Task.isCancelled { break }
                        self.handleSSEEvent(ev)
                    }
                } catch {
                    if !Task.isCancelled {
                        self.isConnected = false
                    }
                }
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    private func handleSSEEvent(_ event: SSEEvent) {
        switch event.event {
        case "connected":
            isConnected = true
        case "prompt_created":
            if let data = event.data.data(using: .utf8),
               let prompt = try? JSONDecoder().decode(PendingPromptRecord.self, from: data) {
                if !pendingPrompts.contains(where: { $0.id == prompt.id }) {
                    pendingPrompts.insert(prompt, at: 0)
                    NotificationManager.shared.postPromptNotification(for: prompt)
                }
            } else {
                Task { await refreshDataOnly() }
            }
        case "prompt_resolved":
            if let data = event.data.data(using: .utf8),
               let resolved = try? JSONDecoder().decode(PendingPromptRecord.self, from: data) {
                pendingPrompts.removeAll { $0.id == resolved.id }
                if activePromptFromTurn?.persistedPromptId == resolved.id {
                    activePromptFromTurn = nil
                }
            }
            Task { await refreshDataOnly() }
        case "entity_updated":
            Task { await refreshDataOnly() }
        case "settings_updated":
            Task {
                if let updated = try? await client.getSettings() {
                    settings = updated
                }
            }
        default:
            break
        }
    }

    // MARK: - Agent Commands

    func submitCommand(_ text: String) async {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        isBusy = true
        errorMessage = nil
        defer { isBusy = false }

        do {
            let reply = try await client.sendTurn(message: trimmed)
            commandHistory.insert(TurnHistoryEntry(userMessage: trimmed, response: reply), at: 0)
            activePromptFromTurn = reply.prompt
            await refreshDataOnly()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func resetConversationContext() async {
        do {
            try await client.resetTurnHistory()
            commandHistory.removeAll()
            activePromptFromTurn = nil
            statusBanner = "Ephemeral context cleared."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    // MARK: - Mechanical Prompt Resolution (Zero LLM)

    func respondToPrompt(
        promptId: String,
        optionId: String,
        extra: [String: JSONValue] = [:]
    ) async {
        errorMessage = nil
        do {
            let resolved = try await client.respondPrompt(
                promptId: promptId,
                optionId: optionId,
                extra: extra
            )
            pendingPrompts.removeAll { $0.id == resolved.id }
            if activePromptFromTurn?.persistedPromptId == resolved.id {
                activePromptFromTurn = nil
            }
            statusBanner = resolved.status == "dismissed" ? "Cancelled." : "Applied."
            await refreshDataOnly()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    // MARK: - Settings

    func saveSettingsPatch(_ patch: [String: JSONValue]) async {
        errorMessage = nil
        do {
            settings = try await client.patchSettings(patch)
            health = try? await client.health()
            statusBanner = "Settings saved."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    // MARK: - Navigation helper

    func jump(toPointer pointer: String) {
        if pointer.hasPrefix("page:") || pointer.hasPrefix("book:") || pointer.hasPrefix("shelf:") {
            selectedSection = .library
        } else if pointer.hasPrefix("event:") {
            selectedSection = .calendar
        } else if pointer.hasPrefix("todo:") {
            selectedSection = .todos
        } else if pointer.hasPrefix("rem:") {
            selectedSection = .reminders
        }
    }
}
