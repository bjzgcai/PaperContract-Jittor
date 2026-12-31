from ...utils.graph import Graph


class HubertStreamingONNX:
    def __init__(self, model_file, device="cuda"):
        self.session = Graph(model_file)

    def forward_chunk(self, input_values):
        encoding_out = self.session.run(None, {"input_values": input_values.reshape(1, -1)})[0]
        return encoding_out
