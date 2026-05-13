package tools

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestEditTool_Schema(t *testing.T) {
	tool := &EditTool{}

	schema := tool.Schema()
	if schema.Name != "edit" {
		t.Errorf("expected name 'edit', got '%s'", schema.Name)
	}

	for _, name := range []string{"filePath", "oldString", "newString", "replaceAll"} {
		if _, ok := schema.Parameters.Properties.Get(name); !ok {
			t.Errorf("expected %q property in schema", name)
		}
	}
}

func TestEditTool_ExecuteExactReplace(t *testing.T) {
	filePath := writeTempEditFile(t, "one\ntwo\nthree\n")

	result, err := (&EditTool{}).Execute(map[string]any{
		"filePath":  filePath,
		"oldString": "two",
		"newString": "TWO",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if got := readTempEditFile(t, filePath); got != "one\nTWO\nthree\n" {
		t.Fatalf("unexpected file content: %q", got)
	}
	if !strings.Contains(result, "Edit applied successfully") || !strings.Contains(result, "-two") || !strings.Contains(result, "+TWO") {
		t.Fatalf("unexpected result: %s", result)
	}
}

func TestEditTool_ExecuteCreateWithEmptyOldString(t *testing.T) {
	filePath := filepath.Join(t.TempDir(), "nested", "created.txt")

	_, err := (&EditTool{}).Execute(map[string]any{
		"filePath":  filePath,
		"oldString": "",
		"newString": "created\n",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if got := readTempEditFile(t, filePath); got != "created\n" {
		t.Fatalf("unexpected file content: %q", got)
	}
}

func TestEditTool_ExecuteReplaceAll(t *testing.T) {
	filePath := writeTempEditFile(t, "x\nx\n")

	_, err := (&EditTool{}).Execute(map[string]any{
		"filePath":   filePath,
		"oldString":  "x",
		"newString":  "y",
		"replaceAll": true,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if got := readTempEditFile(t, filePath); got != "y\ny\n" {
		t.Fatalf("unexpected file content: %q", got)
	}
}

func TestEditTool_ExecuteDuplicateRequiresContext(t *testing.T) {
	filePath := writeTempEditFile(t, "x\nx\n")

	_, err := (&EditTool{}).Execute(map[string]any{
		"filePath":  filePath,
		"oldString": "x",
		"newString": "y",
	})
	if err == nil || !strings.Contains(err.Error(), "multiple matches") {
		t.Fatalf("expected multiple matches error, got %v", err)
	}
}

func TestEditTool_ExecuteLineTrimmedFallback(t *testing.T) {
	filePath := writeTempEditFile(t, "func main() {\n\tprintln(\"hello\")\n}\n")

	_, err := (&EditTool{}).Execute(map[string]any{
		"filePath":  filePath,
		"oldString": "func main() {\n    println(\"hello\")\n}",
		"newString": "func main() {\n\tprintln(\"hi\")\n}",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if got := readTempEditFile(t, filePath); got != "func main() {\n\tprintln(\"hi\")\n}\n" {
		t.Fatalf("unexpected file content: %q", got)
	}
}

func TestEditTool_ExecutePreservesCRLF(t *testing.T) {
	filePath := writeTempEditFile(t, "a\r\nb\r\n")

	_, err := (&EditTool{}).Execute(map[string]any{
		"filePath":  filePath,
		"oldString": "a\nb",
		"newString": "x\ny",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if got := readTempEditFile(t, filePath); got != "x\r\ny\r\n" {
		t.Fatalf("unexpected file content: %q", got)
	}
}

func TestEditTool_ExecutePreservesBOM(t *testing.T) {
	filePath := filepath.Join(t.TempDir(), "bom.txt")
	if err := os.WriteFile(filePath, append([]byte{0xef, 0xbb, 0xbf}, []byte("hello\n")...), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&EditTool{}).Execute(map[string]any{
		"filePath":  filePath,
		"oldString": "hello",
		"newString": "hi",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	data, err := os.ReadFile(filePath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.HasPrefix(data, []byte{0xef, 0xbb, 0xbf}) {
		t.Fatalf("expected BOM to be preserved: %v", data)
	}
	if string(data[3:]) != "hi\n" {
		t.Fatalf("unexpected file content: %q", string(data[3:]))
	}
}

func TestRegistry_RegisterEdit(t *testing.T) {
	r := NewRegistry()

	r.RegisterEdit()

	if !r.Has("edit") {
		t.Error("expected edit tool to be registered")
	}
}

func TestRegistry_ExecuteEdit(t *testing.T) {
	filePath := writeTempEditFile(t, "before\n")
	r := NewRegistry()
	r.RegisterEdit()

	args := api.NewToolCallFunctionArguments()
	args.Set("filePath", filePath)
	args.Set("oldString", "before")
	args.Set("newString", "after")

	if _, err := r.Execute(api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      "edit",
			Arguments: args,
		},
	}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if got := readTempEditFile(t, filePath); got != "after\n" {
		t.Fatalf("unexpected file content: %q", got)
	}
}

func writeTempEditFile(t *testing.T, content string) string {
	t.Helper()

	filePath := filepath.Join(t.TempDir(), "file.txt")
	if err := os.WriteFile(filePath, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return filePath
}

func readTempEditFile(t *testing.T, filePath string) string {
	t.Helper()

	data, err := os.ReadFile(filePath)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}
