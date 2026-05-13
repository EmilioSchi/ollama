package agent

import (
	"fmt"
	"strings"
)

func planToolDisplayName(toolName string) (string, bool) {
	if toolName == "plan" {
		return "Plan", true
	}
	return "", false
}

func BuildPlanApprovalOptions(args map[string]any) ApprovalPromptOptions {
	return ApprovalPromptOptions{
		AllowlistInfo: "reviewed every time",
		ReviewOnly:    true,
	}
}

func formatPlanToolDisplay(args map[string]any) (string, bool) {
	var sb strings.Builder
	sb.WriteString("Tool: Plan")

	if done, ok := args["done"].(bool); ok && done {
		sb.WriteString("\nMark current task done: true")
	}

	tasks, ok := planApprovalTasksArg(args)
	if ok && len(tasks) > 0 {
		sb.WriteString("\nProposed tasks:")
		for i, task := range tasks {
			fmt.Fprintf(&sb, "\n%d. Title: %s", i+1, task.title)
			if task.details != "" {
				fmt.Fprintf(&sb, "\n   Details: %s", task.details)
			}
		}
	}

	return sb.String(), true
}

func formatPlanApprovalResult(label string, args map[string]any) (string, bool) {
	return fmt.Sprintf("\033[1m%s:\033[0m Plan update", label), true
}

type planApprovalTask struct {
	title   string
	details string
}

func planApprovalTasksArg(args map[string]any) ([]planApprovalTask, bool) {
	value, ok := args["tasks"]
	if !ok {
		return nil, false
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
		return nil, false
	}

	tasks := make([]planApprovalTask, 0, len(rawTasks))
	for _, rawTask := range rawTasks {
		switch task := rawTask.(type) {
		case string:
			if strings.TrimSpace(task) != "" {
				tasks = append(tasks, planApprovalTask{title: strings.TrimSpace(task)})
			}
		case map[string]any:
			title, _ := task["title"].(string)
			details, _ := task["detail"].(string)
			if details == "" {
				details, _ = task["details"].(string)
			}
			if strings.TrimSpace(title) != "" {
				tasks = append(tasks, planApprovalTask{
					title:   strings.TrimSpace(title),
					details: strings.TrimSpace(details),
				})
			}
		}
	}

	return tasks, true
}
