import torch
import pandas as pd


def training_and_testing(model, x_train, x_test, train_loader, test_loader, params, optimizer, criterion, scheduler):
    train_loss_list = []
    test_loss_list = []

    for epoch in range(params.epoch):
        model.train()
        training_loss = 0.0
        for i, (sid, hid) in enumerate(train_loader):
            sid, hid = sid.float(), hid.float()
            optimizer.zero_grad()
            pre_herb = model(sid)
            loss = params.alpha1 * criterion(pre_herb, hid)
            loss.backward()
            optimizer.step()
            training_loss += loss.item()

        print('[Epoch {}]train_loss: '.format(epoch + 1), training_loss / len(train_loader), end='\n')
        train_loss_list.append(training_loss / len(train_loader))

        model.eval()
        test_loss = 0

        if (epoch+1) % 10 == 0 and (epoch+1) != 0:
            topk_p_count = [0 for _ in range(20)]
            topk_r_count = [0 for _ in range(20)]

            for i, (ttsid, tthid) in enumerate(test_loader):
                ttsid, tthid = ttsid.float(), tthid.float()
                ttpre_herb = model(ttsid)
                temp_ttloss = params.alpha1 * criterion(ttpre_herb, tthid)
                test_loss += temp_ttloss

                for i, hid in enumerate(tthid):
                    trueLabel = []
                    for idx, val in enumerate(hid):
                        if val == 1:
                            trueLabel.append(idx)

                    top20_list = [torch.topk(ttpre_herb[i], cnt)[1] for cnt in range(1, 21)]

                    for cnt in range(20):
                        count = 0
                        for pre in top20_list[cnt]:
                            if pre in trueLabel:
                                count += 1
                        topk_p_count[cnt] += count / (cnt + 1)
                        topk_r_count[cnt] += count / len(trueLabel)

            print('test_loss: ', test_loss / len(test_loader))
            print('p5-10-20:', topk_p_count[4] / len(x_test), topk_p_count[9] / len(x_test),
                  topk_p_count[19] / len(x_test))
            print('r5-10-20:', topk_r_count[4] / len(x_test), topk_r_count[9] / len(x_test),
                  topk_r_count[19] / len(x_test))
            print('f1_5-10-20: ',
                  2 * (topk_p_count[4] / len(x_test)) * (topk_r_count[4] / len(x_test)) / (
                          (topk_p_count[4] / len(x_test)) + (topk_r_count[4] / len(x_test))),
                  2 * (topk_p_count[9] / len(x_test)) * (topk_r_count[9] / len(x_test)) / (
                          (topk_p_count[9] / len(x_test)) + (topk_r_count[9] / len(x_test))),
                  2 * (topk_p_count[19] / len(x_test)) * (topk_r_count[19] / len(x_test)) / (
                          (topk_p_count[19] / len(x_test)) + (topk_r_count[19] / len(x_test))))

            test_loss_list.append(test_loss / len(test_loader))
            print('test_loss: '.format(epoch + 1), test_loss / len(test_loader))
        scheduler.step()

    test_loss = 0
    topk_p_count = [0 for _ in range(20)]
    topk_r_count = [0 for _ in range(20)]

    print('-- HR result --')
    for i, (ttsid, tthid) in enumerate(test_loader):
        ttsid, tthid = ttsid.float(), tthid.float()
        ttpre_herb = model(ttsid)
        temp_ttloss = params.alpha1 * criterion(ttpre_herb, tthid)
        test_loss += temp_ttloss

        for i, hid in enumerate(tthid):
            trueLabel = []
            for idx, val in enumerate(hid):
                if val == 1:
                    trueLabel.append(idx)

            top20_list = [torch.topk(ttpre_herb[i], cnt)[1] for cnt in range(1, 21)]

            for cnt in range(20):
                count = 0
                for pre in top20_list[cnt]:
                    if pre in trueLabel:
                        count += 1
                topk_p_count[cnt] += count / (cnt + 1)
                topk_r_count[cnt] += count / len(trueLabel)

    print("----------------------------------------------------------------------------------------------------")
    print('test_loss: ', test_loss / len(test_loader))
    print('p5-10-20:', topk_p_count[4] / len(x_test), topk_p_count[9] / len(x_test), topk_p_count[19] / len(x_test))
    print('r5-10-20:', topk_r_count[4] / len(x_test), topk_r_count[9] / len(x_test), topk_r_count[19] / len(x_test))
    print('f1_5-10-20: ',
          2 * (topk_p_count[4] / len(x_test)) * (topk_r_count[4] / len(x_test)) / (
                      (topk_p_count[4] / len(x_test)) + (topk_r_count[4] / len(x_test))),
          2 * (topk_p_count[9] / len(x_test)) * (topk_r_count[9] / len(x_test)) / (
                      (topk_p_count[9] / len(x_test)) + (topk_r_count[9] / len(x_test))),
          2 * (topk_p_count[19] / len(x_test)) * (topk_r_count[19] / len(x_test)) / (
                      (topk_p_count[19] / len(x_test)) + (topk_r_count[19] / len(x_test))))

    test_df = pd.DataFrame()
    p_test = []
    r_test = []
    f1_test = []

    for i in range(20):
        p_test.append(topk_p_count[i] / len(x_test))
        r_test.append(topk_r_count[i] / len(x_test))
        f1_test.append(2 * p_test[i] * r_test[i] / (p_test[i] + r_test[i]))

    test_df['K'] = [i + 1 for i in range(20)]
    test_df['Precision'] = p_test
    test_df['Recall'] = r_test
    test_df['F1-score'] = f1_test

    return test_df
