// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "NotesBotApp",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "NotesBotApp", targets: ["NotesBotApp"])
    ],
    targets: [
        .executableTarget(
            name: "NotesBotApp",
            path: "Sources/NotesBotApp"
        )
    ]
)
