package tools

import (
	"fmt"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
)

// PlanState stores the session-local task stack used by PlanTool.
type PlanState struct {
	mu    sync.RWMutex
	tasks []PlanTask
}

// PlanTask is a single planned task.
type PlanTask struct {
	Title   string
	Details string
}

// Add pushes tasks onto the top of the plan stack, preserving the provided order.
// Tasks with titles already present in the plan are skipped.
func (p *PlanState) Add(tasks ...PlanTask) ([]PlanTask, []PlanTask) {
	if len(tasks) == 0 {
		return nil, nil
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	seen := make(map[string]bool, len(p.tasks)+len(tasks))
	for _, task := range p.tasks {
		seen[normalizePlanTaskTitle(task.Title)] = true
	}

	added := make([]PlanTask, 0, len(tasks))
	skipped := make([]PlanTask, 0)
	for _, task := range tasks {
		task = cleanPlanTask(task)
		key := normalizePlanTaskTitle(task.Title)
		if seen[key] {
			skipped = append(skipped, task)
			continue
		}
		seen[key] = true
		added = append(added, task)
	}

	if len(added) == 0 {
		return nil, skipped
	}

	p.tasks = append(append([]PlanTask(nil), added...), p.tasks...)
	return added, skipped
}

// Done removes and returns the current task from the top of the stack.
func (p *PlanState) Done() (PlanTask, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if len(p.tasks) == 0 {
		return PlanTask{}, false
	}

	task := p.tasks[0]
	p.tasks = append([]PlanTask(nil), p.tasks[1:]...)
	return task, true
}

// Clear removes all planned tasks.
func (p *PlanState) Clear() {
	p.mu.Lock()
	defer p.mu.Unlock()

	p.tasks = nil
}

// Snapshot returns a copy of the current plan stack.
func (p *PlanState) Snapshot() []PlanTask {
	p.mu.RLock()
	defer p.mu.RUnlock()

	return append([]PlanTask(nil), p.tasks...)
}

// Content returns the formatted plan stack for injection into the chat request.
func (p *PlanState) Content() string {
	tasks := p.Snapshot()
	if len(tasks) == 0 {
		return ""
	}

	var sb strings.Builder
	sb.WriteString("Current plan:\n")
	sb.WriteString("Main task (do now):\n")
	fmt.Fprintf(&sb, "1. %s\n", tasks[0].Title)
	if tasks[0].Details != "" {
		sb.WriteString("Implementation details:\n")
		sb.WriteString(tasks[0].Details)
		if !strings.HasSuffix(tasks[0].Details, "\n") {
			sb.WriteString("\n")
		}
	}

	if len(tasks) > 1 {
		sb.WriteString("\nFuture tasks (do later, not now):\n")
		for i, task := range tasks[1:] {
			fmt.Fprintf(&sb, "%d. %s\n", i+2, task.Title)
		}
	} else {
		sb.WriteString("\nFuture tasks: none.\n")
	}

	sb.WriteString("\nThe main task is item 1. Future tasks are context only; do not execute them until they become item 1 after a done: true update.")
	sb.WriteString(" When item 1 is complete, call the plan tool with done: true.")
	sb.WriteString(" If scope changes, call the plan tool with tasks: [{title, detail}] to push new priority tasks on top.")
	sb.WriteString(" When a plan already exists, add at most one new task at a time.")
	sb.WriteString(" Continue executing the user's request after updating the plan.")
	return sb.String()
}

func (p *PlanState) result() string {
	content := p.Content()
	if content == "" {
		return "Plan is empty."
	}
	return content
}

// PlanTool updates the session-local task stack.
type PlanTool struct {
	State *PlanState
}

// Name returns the tool name.
func (p *PlanTool) Name() string {
	return "plan"
}

// Description returns a description of the tool.
func (p *PlanTool) Description() string {
	return "Manage a session-local stack of planned tasks. Use tasks to push one or more priority tasks on top, and done when the current top task is complete. Each task must include a short title and may include an optional detail field with longer implementation guidance."
}

// Schema returns the tool's parameter schema.
func (p *PlanTool) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("tasks", api.ToolProperty{
		Type: api.PropertyType{"array"},
		Items: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"title": map[string]any{
					"type":        "string",
					"description": "Short task description used in future task summaries and duplicate checks.",
				},
				"detail": map[string]any{
					"type":        "string",
					"description": "Optional longer implementation guidance shown when this is the main task.",
				},
			},
			"required": []string{"title"},
		},
		Description: "Tasks to push onto the top of the plan. Prefer objects with title and optional detail. The first item becomes the current task. Duplicate titles already in the plan are skipped. If a plan already exists, provide at most one task.",
	})
	props.Set("done", api.ToolProperty{
		Type:        api.PropertyType{"boolean"},
		Description: "Set true when the current top task is complete. If tasks are also provided, done is applied first.",
	})

	return api.ToolFunction{
		Name:        p.Name(),
		Description: p.Description(),
		Parameters: api.ToolFunctionParameters{
			Type:       "object",
			Properties: props,
		},
	}
}

// Execute updates the plan stack.
func (p *PlanTool) Execute(args map[string]any) (string, error) {
	if p.State == nil {
		return "", fmt.Errorf("plan state is not configured")
	}

	done, err := planDoneArg(args)
	if err != nil {
		return "", err
	}

	tasks, hasTasks, err := planTasksArg(args)
	if err != nil {
		return "", err
	}
	if !done && !hasTasks {
		return "", fmt.Errorf("provide tasks or set done to true")
	}

	var messages []string
	if done {
		task, ok := p.State.Done()
		if !ok {
			messages = append(messages, "No current task to mark done.")
		} else {
			messages = append(messages, fmt.Sprintf("Completed current task: %s", task.Title))
		}
	}

	if hasTasks {
		if len(tasks) > 1 && len(p.State.Snapshot()) > 0 {
			messages = append(messages, "Plan update rejected: a plan already exists, so add only one new task at a time. Review the current plan and submit a single next step.")
			return strings.Join(messages, "\n") + "\n\n" + p.State.result(), nil
		}

		added, skipped := p.State.Add(tasks...)
		if len(added) == 1 {
			messages = append(messages, "Task added.")
		} else if len(added) > 1 {
			messages = append(messages, fmt.Sprintf("%d tasks added.", len(added)))
		}
		if len(skipped) == 1 {
			messages = append(messages, fmt.Sprintf("Skipped duplicate task: %s", skipped[0].Title))
		} else if len(skipped) > 1 {
			var titles []string
			for _, task := range skipped {
				titles = append(titles, task.Title)
			}
			messages = append(messages, fmt.Sprintf("Skipped duplicate tasks: %s", strings.Join(titles, ", ")))
		}
		if len(added) == 0 && !done {
			return "", fmt.Errorf("all provided tasks already exist in the plan")
		}
	}

	return strings.Join(messages, "\n") + "\n\n" + p.State.result(), nil
}

func planDoneArg(args map[string]any) (bool, error) {
	value, ok := args["done"]
	if !ok {
		return false, nil
	}

	done, ok := value.(bool)
	if !ok {
		return false, fmt.Errorf("done parameter must be a boolean")
	}
	return done, nil
}

func planTasksArg(args map[string]any) ([]PlanTask, bool, error) {
	value, ok := args["tasks"]
	if !ok {
		return nil, false, nil
	}

	var rawTasks []any
	switch tasks := value.(type) {
	case []any:
		rawTasks = tasks
	case []string:
		rawTasks = make([]any, len(tasks))
		for i, task := range tasks {
			rawTasks[i] = task
		}
	default:
		return nil, false, fmt.Errorf("tasks parameter must be an array of task objects or strings")
	}

	if len(rawTasks) == 0 {
		return nil, false, fmt.Errorf("tasks parameter must include at least one task")
	}

	tasks := make([]PlanTask, 0, len(rawTasks))
	for _, rawTask := range rawTasks {
		task, err := planTaskArg(rawTask)
		if err != nil {
			return nil, false, err
		}
		tasks = append(tasks, task)
	}

	return tasks, true, nil
}

func planTaskArg(rawTask any) (PlanTask, error) {
	if task, ok := rawTask.(string); ok {
		task = strings.TrimSpace(task)
		if task == "" {
			return PlanTask{}, fmt.Errorf("tasks parameter must not include empty tasks")
		}
		return PlanTask{Title: collapseWhitespace(task)}, nil
	}

	taskMap, ok := rawTask.(map[string]any)
	if !ok {
		return PlanTask{}, fmt.Errorf("tasks parameter must be an array of task objects or strings")
	}

	title, ok := taskMap["title"].(string)
	if !ok {
		return PlanTask{}, fmt.Errorf("task title must be a string")
	}

	task := PlanTask{Title: title}
	if detail, ok := taskMap["detail"]; ok {
		detailString, ok := detail.(string)
		if !ok {
			return PlanTask{}, fmt.Errorf("task detail must be a string")
		}
		task.Details = detailString
	} else if details, ok := taskMap["details"]; ok {
		detailsString, ok := details.(string)
		if !ok {
			return PlanTask{}, fmt.Errorf("task details must be a string")
		}
		task.Details = detailsString
	}

	task = cleanPlanTask(task)
	if task.Title == "" {
		return PlanTask{}, fmt.Errorf("task title must not be empty")
	}

	return task, nil
}

func cleanPlanTask(task PlanTask) PlanTask {
	task.Title = collapseWhitespace(strings.TrimSpace(task.Title))
	task.Details = strings.TrimSpace(task.Details)
	return task
}

func normalizePlanTaskTitle(title string) string {
	return strings.ToLower(collapseWhitespace(strings.TrimSpace(title)))
}

func collapseWhitespace(value string) string {
	return strings.Join(strings.Fields(value), " ")
}
