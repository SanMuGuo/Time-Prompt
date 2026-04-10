from models.TimePrompt import Model as TimePromptModel


MODEL_REGISTRY = {
    'TimePrompt': TimePromptModel,
}


def available_models():
    return sorted(MODEL_REGISTRY.keys())


def build_model(args):
    return MODEL_REGISTRY[args.model](args)
