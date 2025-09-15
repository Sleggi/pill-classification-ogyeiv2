def train_one_epoch(model, train_loader, criterion, optimizer, device):
    total_loss = 0.

    for batch_index, (inputs, labels) in enumerate(train_loader, start=1):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / batch_index
    return avg_loss