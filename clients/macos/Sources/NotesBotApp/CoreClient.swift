import Foundation

enum CoreAPIError: LocalizedError, Sendable {
    case invalidURL(String)
    case httpError(statusCode: Int, message: String)
    case badResponse

    var errorDescription: String? {
        switch self {
        case .invalidURL(let path):
            return "Invalid URL: \(path)"
        case .httpError(let code, let message):
            return "Server error (\(code)): \(message)"
        case .badResponse:
            return "Unexpected response from notes-core."
        }
    }
}

struct SSEEvent: Sendable {
    let event: String
    let data: String
}

/// Stateless REST + SSE client talking to local notes-core (default http://127.0.0.1:7420).
final class CoreClient: Sendable {
    let baseURL: URL
    private let session: URLSession
    private let sseSession: URLSession

    init(baseURLString: String = "http://127.0.0.1:7420") {
        let cleaned = baseURLString.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        self.baseURL = URL(string: cleaned) ?? URL(string: "http://127.0.0.1:7420")!

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 190
        config.timeoutIntervalForResource = 210
        self.session = URLSession(configuration: config)

        let sseConfig = URLSessionConfiguration.default
        sseConfig.timeoutIntervalForRequest = 60
        sseConfig.timeoutIntervalForResource = .greatestFiniteMagnitude
        self.sseSession = URLSession(configuration: sseConfig)
    }

    // MARK: - Low-level HTTP

    private func makeURL(path: String, query: [URLQueryItem] = []) throws -> URL {
        let encodedPath = path.hasPrefix("/") ? String(path.dropFirst()) : path
        guard var components = URLComponents(
            url: baseURL.appendingPathComponent(encodedPath),
            resolvingAgainstBaseURL: false
        ) else {
            throw CoreAPIError.invalidURL(path)
        }
        if !query.isEmpty {
            components.queryItems = query
        }
        guard let url = components.url else {
            throw CoreAPIError.invalidURL(path)
        }
        return url
    }

    private func request<T: Decodable>(
        method: String,
        path: String,
        query: [URLQueryItem] = [],
        body: Data? = nil,
        as type: T.Type = T.self
    ) async throws -> T {
        let url = try makeURL(path: path, query: query)
        var req = URLRequest(url: url)
        req.httpMethod = method
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await session.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw CoreAPIError.badResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            let msg = Self.extractErrorDetail(from: data)
            throw CoreAPIError.httpError(statusCode: http.statusCode, message: msg)
        }
        return try JSONDecoder().decode(T.self, from: data)
    }

    private func requestNoContent(
        method: String,
        path: String,
        body: Data? = nil
    ) async throws {
        let url = try makeURL(path: path)
        var req = URLRequest(url: url)
        req.httpMethod = method
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await session.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw CoreAPIError.badResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            let msg = Self.extractErrorDetail(from: data)
            throw CoreAPIError.httpError(statusCode: http.statusCode, message: msg)
        }
    }

    private func encodeJSON<T: Encodable>(_ value: T) throws -> Data {
        try JSONEncoder().encode(value)
    }

    private static func extractErrorDetail(from data: Data) -> String {
        if let obj = try? JSONDecoder().decode([String: JSONValue].self, from: data),
           let detail = obj["detail"]?.stringValue {
            return detail
        }
        return String(data: data, encoding: .utf8) ?? "Request failed"
    }

    // MARK: - Health & Settings

    func health() async throws -> HealthResponse {
        try await request(method: "GET", path: "/api/v1/health")
    }

    func getSettings() async throws -> RuntimeSettings {
        try await request(method: "GET", path: "/api/v1/settings")
    }

    func patchSettings(_ updates: [String: JSONValue]) async throws -> RuntimeSettings {
        try await request(
            method: "PATCH",
            path: "/api/v1/settings",
            body: try encodeJSON(updates)
        )
    }

    // MARK: - Agent Turn

    func sendTurn(message: String) async throws -> AgentResponse {
        try await request(
            method: "POST",
            path: "/api/v1/turn",
            body: try encodeJSON(["message": message])
        )
    }

    func resetTurnHistory() async throws {
        try await requestNoContent(method: "POST", path: "/api/v1/turn/reset")
    }

    // MARK: - Pending Prompts (Mechanical)

    func listPrompts(status: String = "open") async throws -> [PendingPromptRecord] {
        try await request(
            method: "GET",
            path: "/api/v1/prompts",
            query: [URLQueryItem(name: "status", value: status)]
        )
    }

    func respondPrompt(
        promptId: String,
        optionId: String,
        extra: [String: JSONValue] = [:]
    ) async throws -> PendingPromptRecord {
        let payload: [String: JSONValue] = [
            "option_id": .string(optionId),
            "extra": .object(extra)
        ]
        return try await request(
            method: "POST",
            path: "/api/v1/prompts/\(promptId)/respond",
            body: try encodeJSON(payload)
        )
    }

    // MARK: - Search

    func search(
        query: String,
        entityTypes: [String]? = nil,
        shelf: String? = nil,
        limit: Int = 20
    ) async throws -> [SearchResultRecord] {
        var payload: [String: JSONValue] = [
            "query": .string(query),
            "limit": .int(limit)
        ]
        if let entityTypes, !entityTypes.isEmpty {
            payload["entity_types"] = .array(entityTypes.map { .string($0) })
        }
        if let shelf, !shelf.isEmpty {
            payload["shelf"] = .string(shelf)
        }
        return try await request(
            method: "POST",
            path: "/api/v1/search",
            body: try encodeJSON(payload)
        )
    }

    // MARK: - Library

    func listShelves() async throws -> [ShelfRecord] {
        try await request(method: "GET", path: "/api/v1/library/shelves")
    }

    func createShelf(name: String, description: String = "") async throws -> ShelfRecord {
        try await request(
            method: "POST",
            path: "/api/v1/library/shelves",
            body: try encodeJSON(["name": name, "description": description])
        )
    }

    func updateShelf(
        pointer: String,
        name: String? = nil,
        description: String? = nil
    ) async throws -> ShelfRecord {
        var payload: [String: JSONValue] = [:]
        if let name { payload["name"] = .string(name) }
        if let description { payload["description"] = .string(description) }
        return try await request(
            method: "PATCH",
            path: "/api/v1/library/shelves/\(pointer)",
            body: try encodeJSON(payload)
        )
    }

    func deleteShelf(pointer: String) async throws {
        try await requestNoContent(method: "DELETE", path: "/api/v1/library/shelves/\(pointer)")
    }

    func listBooks(shelf: String? = nil) async throws -> [BookRecord] {
        let q = shelf.map { [URLQueryItem(name: "shelf", value: $0)] } ?? []
        return try await request(method: "GET", path: "/api/v1/library/books", query: q)
    }

    func createBook(shelf: String, title: String, description: String = "") async throws -> BookRecord {
        try await request(
            method: "POST",
            path: "/api/v1/library/books",
            body: try encodeJSON(["shelf": shelf, "title": title, "description": description])
        )
    }

    func linkPageToBook(
        bookPointer: String,
        pagePointer: String,
        allowCrossShelf: Bool
    ) async throws -> BookRecord {
        let payload: [String: JSONValue] = [
            "page_pointer": .string(pagePointer),
            "allow_cross_shelf": .bool(allowCrossShelf)
        ]
        return try await request(
            method: "POST",
            path: "/api/v1/library/books/\(bookPointer)/pages",
            body: try encodeJSON(payload)
        )
    }

    func unlinkPageFromBook(bookPointer: String, pagePointer: String) async throws -> BookRecord {
        try await request(
            method: "DELETE",
            path: "/api/v1/library/books/\(bookPointer)/pages/\(pagePointer)"
        )
    }

    func deleteBook(pointer: String) async throws {
        try await requestNoContent(method: "DELETE", path: "/api/v1/library/books/\(pointer)")
    }

    func listPages(shelf: String? = nil) async throws -> [PageRecord] {
        let q = shelf.map { [URLQueryItem(name: "shelf", value: $0)] } ?? []
        return try await request(method: "GET", path: "/api/v1/library/pages", query: q)
    }

    func createPage(
        shelf: String,
        title: String,
        body: String,
        tags: [String] = []
    ) async throws -> PageRecord {
        let payload: [String: JSONValue] = [
            "shelf": .string(shelf),
            "title": .string(title),
            "body": .string(body),
            "tags": .array(tags.map { .string($0) })
        ]
        return try await request(
            method: "POST",
            path: "/api/v1/library/pages",
            body: try encodeJSON(payload)
        )
    }

    func updatePage(
        pointer: String,
        title: String,
        body: String,
        tags: [String],
        shelf: String? = nil
    ) async throws -> PageRecord {
        var payload: [String: JSONValue] = [
            "title": .string(title),
            "body": .string(body),
            "tags": .array(tags.map { .string($0) })
        ]
        if let shelf {
            payload["shelf"] = .string(shelf)
        }
        return try await request(
            method: "PATCH",
            path: "/api/v1/library/pages/\(pointer)",
            body: try encodeJSON(payload)
        )
    }

    func deletePage(pointer: String) async throws {
        try await requestNoContent(method: "DELETE", path: "/api/v1/library/pages/\(pointer)")
    }

    // MARK: - Calendar

    func listEvents() async throws -> [EventRecord] {
        try await request(method: "GET", path: "/api/v1/calendar/events")
    }

    func createEvent(
        title: String,
        startAt: String,
        endAt: String? = nil,
        description: String = "",
        recurrence: RecurrenceRule? = nil,
        tags: [String] = [],
        shelf: String? = nil
    ) async throws -> EventRecord {
        struct Body: Encodable {
            let title: String
            let start_at: String
            let end_at: String?
            let description: String
            let timezone: String
            let recurrence: RecurrenceRule?
            let tags: [String]
            let shelf: String?
        }
        let body = Body(
            title: title,
            start_at: startAt,
            end_at: endAt,
            description: description,
            timezone: "UTC",
            recurrence: recurrence,
            tags: tags,
            shelf: shelf
        )
        return try await request(
            method: "POST",
            path: "/api/v1/calendar/events",
            body: try encodeJSON(body)
        )
    }

    func updateEvent(
        pointer: String,
        title: String? = nil,
        description: String? = nil,
        startAt: String? = nil,
        endAt: String? = nil,
        clearEndAt: Bool = false,
        recurrence: RecurrenceRule? = nil,
        clearRecurrence: Bool = false,
        tags: [String]? = nil,
        shelf: String? = nil
    ) async throws -> EventRecord {
        struct Body: Encodable {
            let title: String?
            let description: String?
            let start_at: String?
            let end_at: String?
            let clear_end_at: Bool
            let recurrence: RecurrenceRule?
            let clear_recurrence: Bool
            let tags: [String]?
            let shelf: String?
        }
        let body = Body(
            title: title,
            description: description,
            start_at: startAt,
            end_at: endAt,
            clear_end_at: clearEndAt,
            recurrence: recurrence,
            clear_recurrence: clearRecurrence,
            tags: tags,
            shelf: shelf
        )
        return try await request(
            method: "PATCH",
            path: "/api/v1/calendar/events/\(pointer)",
            body: try encodeJSON(body)
        )
    }

    func listOccurrences(eventPointer: String) async throws -> [EventOccurrenceRecord] {
        try await request(
            method: "GET",
            path: "/api/v1/calendar/events/\(eventPointer)/occurrences"
        )
    }

    func resolveOccurrence(
        occurrenceId: String,
        action: String,
        rescheduledTo: String? = nil
    ) async throws -> EventOccurrenceRecord {
        var payload: [String: JSONValue] = ["action": .string(action)]
        if let rescheduledTo {
            payload["rescheduled_to"] = .string(rescheduledTo)
        }
        return try await request(
            method: "POST",
            path: "/api/v1/calendar/occurrences/\(occurrenceId)/resolve",
            body: try encodeJSON(payload)
        )
    }

    func deleteEvent(pointer: String) async throws {
        try await requestNoContent(method: "DELETE", path: "/api/v1/calendar/events/\(pointer)")
    }

    // MARK: - To-dos

    func listTodos(status: String? = nil) async throws -> [TodoRecord] {
        let q = status.map { [URLQueryItem(name: "status", value: $0)] } ?? []
        return try await request(method: "GET", path: "/api/v1/todos", query: q)
    }

    func createTodo(
        title: String,
        notes: String = "",
        dueAt: String? = nil,
        shelf: String? = nil,
        tags: [String] = []
    ) async throws -> TodoRecord {
        var payload: [String: JSONValue] = [
            "title": .string(title),
            "notes": .string(notes),
            "tags": .array(tags.map { .string($0) })
        ]
        if let dueAt { payload["due_at"] = .string(dueAt) }
        if let shelf, !shelf.isEmpty { payload["shelf"] = .string(shelf) }
        return try await request(
            method: "POST",
            path: "/api/v1/todos",
            body: try encodeJSON(payload)
        )
    }

    func updateTodo(
        pointer: String,
        title: String? = nil,
        notes: String? = nil,
        status: String? = nil,
        dueAt: String? = nil,
        clearDueAt: Bool = false,
        shelf: String? = nil,
        tags: [String]? = nil
    ) async throws -> TodoRecord {
        var payload: [String: JSONValue] = [:]
        if let title { payload["title"] = .string(title) }
        if let notes { payload["notes"] = .string(notes) }
        if let status { payload["status"] = .string(status) }
        if let dueAt { payload["due_at"] = .string(dueAt) }
        if clearDueAt { payload["clear_due_at"] = .bool(true) }
        if let shelf { payload["shelf"] = .string(shelf) }
        if let tags { payload["tags"] = .array(tags.map { .string($0) }) }
        return try await request(
            method: "PATCH",
            path: "/api/v1/todos/\(pointer)",
            body: try encodeJSON(payload)
        )
    }

    func updateTodoStatus(pointer: String, status: String) async throws -> TodoRecord {
        try await updateTodo(pointer: pointer, status: status)
    }

    func deleteTodo(pointer: String) async throws {
        try await requestNoContent(method: "DELETE", path: "/api/v1/todos/\(pointer)")
    }

    // MARK: - Reminders

    func listReminders(status: String? = nil) async throws -> [ReminderRecord] {
        let q = status.map { [URLQueryItem(name: "status", value: $0)] } ?? []
        return try await request(method: "GET", path: "/api/v1/reminders", query: q)
    }

    func createReminder(
        message: String,
        triggerAt: String,
        recurrence: RecurrenceRule? = nil,
        targets: [String] = []
    ) async throws -> ReminderRecord {
        struct Body: Encodable {
            let message: String
            let trigger_at: String
            let recurrence: RecurrenceRule?
            let targets: [String]
        }
        let body = Body(
            message: message,
            trigger_at: triggerAt,
            recurrence: recurrence,
            targets: targets
        )
        return try await request(
            method: "POST",
            path: "/api/v1/reminders",
            body: try encodeJSON(body)
        )
    }

    func updateReminder(
        pointer: String,
        message: String? = nil,
        triggerAt: String? = nil,
        recurrence: RecurrenceRule? = nil,
        clearRecurrence: Bool = false,
        status: String? = nil,
        targets: [String]? = nil
    ) async throws -> ReminderRecord {
        struct Body: Encodable {
            let message: String?
            let trigger_at: String?
            let recurrence: RecurrenceRule?
            let clear_recurrence: Bool
            let status: String?
            let targets: [String]?
        }
        let body = Body(
            message: message,
            trigger_at: triggerAt,
            recurrence: recurrence,
            clear_recurrence: clearRecurrence,
            status: status,
            targets: targets
        )
        return try await request(
            method: "PATCH",
            path: "/api/v1/reminders/\(pointer)",
            body: try encodeJSON(body)
        )
    }

    func updateReminderStatus(pointer: String, status: String) async throws -> ReminderRecord {
        try await updateReminder(pointer: pointer, status: status)
    }

    func deleteReminder(pointer: String) async throws {
        try await requestNoContent(method: "DELETE", path: "/api/v1/reminders/\(pointer)")
    }

    // MARK: - SSE Stream

    func streamEvents() -> AsyncThrowingStream<SSEEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let url = try self.makeURL(path: "/api/v1/events/stream")
                    var req = URLRequest(url: url)
                    req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    let (bytes, response) = try await self.sseSession.bytes(for: req)
                    guard let http = response as? HTTPURLResponse,
                          (200..<300).contains(http.statusCode) else {
                        throw CoreAPIError.badResponse
                    }

                    var currentEvent = "message"
                    var dataLines: [String] = []
                    var lineBuffer: [UInt8] = []

                    // URLSession.AsyncBytes.lines skips blank lines, which breaks SSE event framing.
                    // Parse raw UTF-8 lines directly so empty separator lines flush events.
                    func processLine(_ rawBytes: [UInt8]) {
                        var slice = rawBytes[...]
                        if slice.last == 0x0D { // strip trailing '\r' for CRLF streams
                            slice = slice.dropLast()
                        }
                        let line = String(decoding: slice, as: UTF8.self)
                        if line.hasPrefix(":") {
                            return
                        } else if line.hasPrefix("event:") {
                            currentEvent = line.dropFirst(6).trimmingCharacters(in: .whitespaces)
                        } else if line.hasPrefix("data:") {
                            dataLines.append(line.dropFirst(5).trimmingCharacters(in: .whitespaces))
                        } else if line.isEmpty {
                            if !dataLines.isEmpty {
                                continuation.yield(
                                    SSEEvent(event: currentEvent, data: dataLines.joined(separator: "\n"))
                                )
                            }
                            currentEvent = "message"
                            dataLines.removeAll()
                        }
                    }

                    for try await byte in bytes {
                        if Task.isCancelled { break }
                        if byte == 0x0A { // '\n'
                            processLine(lineBuffer)
                            lineBuffer.removeAll(keepingCapacity: true)
                        } else {
                            lineBuffer.append(byte)
                        }
                    }
                    if !lineBuffer.isEmpty {
                        processLine(lineBuffer)
                        lineBuffer.removeAll()
                    }
                    if !dataLines.isEmpty {
                        continuation.yield(
                            SSEEvent(event: currentEvent, data: dataLines.joined(separator: "\n"))
                        )
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }
}
